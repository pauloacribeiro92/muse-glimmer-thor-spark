import json
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def launch(device, **options):
    out = subprocess.check_output(
        ["bash", "muse", device, "serve"],
        cwd=ROOT,
        text=True,
        env={"PATH": os.environ["PATH"], "DRY_RUN": "1", **options},
    )
    return [shlex.split(line) for line in out.splitlines()]


class Recipe(unittest.TestCase):
    def test_thor(self):
        (cmd,) = launch("thor", MODEL="abl", PROFILE="long")
        self.assertIn("409600", cmd)
        self.assertIn("muse-glimmer-1.5-30b-abl-nvfp4", cmd)
        self.assertIn("TORCH_CUDA_ARCH_LIST=11.0", cmd)
        self.assertEqual(sum("/cu130/" in part for part in cmd), 3)
        self.assertIn("127.0.0.1", cmd)
        self.assertIn("19327352832", cmd)
        self.assertTrue(any("/overlay/model-00005" in part for part in cmd))

    def test_spark(self):
        check, cmd = launch("spark")
        self.assertIn("--verify", check)
        self.assertIn("muse-glimmer-1.5-30b-nvfp4", cmd)
        self.assertIn("32768", cmd)
        for args in (check, cmd):
            self.assertIn("--gpus", args)
            self.assertIn("MUSE_MARLIN_MAX_ROWS=64", args)
            self.assertIn("TORCH_CUDA_ARCH_LIST=12.1", args)
            self.assertIn("FLASHINFER_CUDA_ARCH_LIST=12.1a", args)
            for value in ("cu130", "cuda-13.0", "NVIDIA_DISABLE_REQUIRE"):
                self.assertNotIn(value, " ".join(args))

    def test_marlin(self):
        for gpu in ("thor", "spark"):
            (cmd,) = launch(gpu, KERNEL="marlin")
            self.assertNotIn("thor_mlp.py", " ".join(cmd))
            self.assertIn("4096", cmd)

    def test_results(self):
        results = ROOT / "results"
        actual = subprocess.check_output(
            [sys.executable, ROOT / "benchmarks/summarize.py"], cwd=results
        )
        self.assertEqual(actual, (results / "timing.csv").read_bytes())
        for n in (262144, 409600):
            row = json.loads((results / f"pi-{n}.json").read_text())
            self.assertEqual(row["expected"], row["turns"][0]["args"])
            self.assertEqual(row["receipt"], row["turns"][1]["text"])
            self.assertEqual(row["count"], row["turns"][0]["usage"]["input"])
            self.assertLessEqual(abs(n - row["count"] - 1100), 1)

    def test_readme_ledger(self):
        import csv

        with open(ROOT / "results/timing.csv") as f:
            runs = {r["run"]: r["ledger_correct"] for r in csv.DictReader(f)}
        row = next(
            line
            for line in (ROOT / "README.md").read_text().splitlines()
            if line.startswith("| Ledger correct |")
        )
        marlin, mixed = [c.strip() for c in row.strip("|").split("|")[1:3]]
        for cell, run in (
            (marlin, "muse-abl-answer-long-marlin"),
            (mixed, "muse-abl-answer-long-dual"),
        ):
            self.assertEqual(cell.startswith("Yes"), runs[run] == "True", run)


if __name__ == "__main__":
    unittest.main()
