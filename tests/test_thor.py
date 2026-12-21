import json
import subprocess
import sys
import unittest
from pathlib import Path

from test_release import launch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/thor"


class Thor(unittest.TestCase):
    def test_gates(self):
        for bf16 in ("0", "1"):
            for packed in ("0", "1"):
                (cmd,) = launch(
                    "thor",
                    MODEL="abl",
                    PROFILE="parallel",
                    BATCH_TOKENS="1024",
                    BF16_PREFILL=bf16,
                    PACKED_DECODE=packed,
                )
                self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "1024")
                self.assertEqual("MUSE_BF16_PREFILL=1" in cmd, bf16 == "1")
                self.assertEqual("MUSE_PACKED_DECODE=1" in cmd, packed == "1")
                for name in ("thor_decode.py", "flash_attn.py"):
                    self.assertEqual(
                        any(arg.endswith("/" + name + ":ro") for arg in cmd),
                        packed == "1",
                    )
                suffix = ("-bf16" if bf16 == "1" else "") + (
                    "-packed" if packed == "1" else ""
                )
                self.assertIn("thor-dual-64" + suffix + ":/root/.cache", " ".join(cmd))
        for flag in ("BF16_PREFILL", "PACKED_DECODE"):
            for device, opts in [
                ("spark", {flag: "1"}),
                ("thor", {flag: "1", "KERNEL": "marlin"}),
                ("thor", {flag: "2"}),
            ]:
                with self.assertRaises(subprocess.CalledProcessError):
                    launch(device, **opts)
        for device in ("thor", "spark"):
            cmd = launch(device)[-1]
            self.assertNotIn("thor_decode.py", " ".join(cmd))
            self.assertNotIn("MUSE_BF16_PREFILL=1", cmd)

    def test_results(self):
        out = subprocess.check_output(
            [sys.executable, ROOT / "benchmarks/thor_summary.py"]
        )
        self.assertEqual(out, (DATA / "summary.txt").read_bytes())
        expected = "Halcyon: 7Q-4482-ZK\nMarrow: B9-1037-TX\nQuillon: M2-8810-PE\nSorrel: K5-2264-WD"
        for name in ("fa2", "packed"):
            row = json.loads((DATA / f"{name}.json").read_text())
            self.assertEqual(row["answer"], expected)
            self.assertEqual(row["prompt_tokens"], 383399)
            self.assertEqual(row["decode_prompt_tokens"], 383469)
            self.assertEqual(row["decode_tokens"], 256)
        rows = json.loads((DATA / "canaries.json").read_text())
        self.assertEqual(len(rows), 18)
        for row in rows:
            self.assertEqual(row["preemptions"], 0)
            self.assertEqual(
                row["quality"], [True, True, True, row["group"] != "threshold"]
            )
