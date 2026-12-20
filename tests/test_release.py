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
        self.assertIn("6442450944", cmd)
        self.assertTrue(any("/overlay/model-00005" in part for part in cmd))

    def test_max(self):
        (cmd,) = launch("thor", PROFILE="max")
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "1048576")
        self.assertEqual(cmd[cmd.index("--kv-cache-memory-bytes") + 1], "16106127360")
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

    def test_matched_batches(self):
        for kernel in ("marlin", "dual"):
            (cmd,) = launch("thor", KERNEL=kernel, PROFILE="long", KV_GIB="18",
                            BATCH_TOKENS="2048", PREFIX_CACHE="0")
            self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "2048")
            self.assertEqual(cmd[cmd.index("--kv-cache-memory-bytes") + 1], "19327352832")
            self.assertIn("--no-enable-prefix-caching", cmd)
            self.assertNotIn("--enable-prefix-caching", cmd)

    def test_manifests(self):
        manifests = list((ROOT / "results/agents/servers").glob("*.json"))
        self.assertEqual(len(manifests), 5)
        for path in manifests:
            manifest = json.loads(path.read_text())
            args = manifest["args"]
            self.assertEqual(args[0], "serve")
            if path.stem != "qwen":
                self.assertEqual(args[args.index("--kv-cache-memory-bytes") + 1], "19327352832")
                batch = "4096" if path.stem == "stock-marlin" else "2048"
                self.assertEqual(args[args.index("--max-num-batched-tokens") + 1], batch)
                self.assertTrue(manifest["mounts"])

    def test_rebuild_agent_summary(self):
        import tempfile
        published = ROOT / "results/agents"
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, ROOT / "agentbench/summarize.py"], cwd=directory,
                env={"RESULTS_DIR": str(published / "sessions")}, check=True,
                stdout=subprocess.DEVNULL,
            )
            for src, dest in (("summary.md", "summary.md"), ("summary/polyglot.csv", "polyglot.csv")):
                self.assertEqual((Path(directory) / src).read_bytes(), (published / dest).read_bytes())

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

    def test_readme_polyglot(self):
        import csv

        rows = {}
        with open(ROOT / "results/agents/polyglot.csv") as f:
            for r in csv.DictReader(f):
                rows.setdefault(r["config"], []).append(r)
        labels = {
            "| Muse, mixed · Pi": "stock-dual-pi",
            "| Muse edited, mixed · Claude Code": "abl-dual-claude",
            "| Muse, mixed · Claude Code": "stock-dual-claude",
            "| Muse, Marlin only · Claude Code": "stock-marlin-claude",
            "| Qwen4 35B-A3B Huihui · Pi": "qwen-pi",
        }
        lines = (ROOT / "README.md").read_text().splitlines()
        for prefix, config in labels.items():
            line = next(l for l in lines if l.startswith(prefix + " "))
            cells = [c.strip() for c in line.strip("|").split("|")]
            data = rows[config]
            passed = sum(r["passed"] == "True" for r in data)
            minutes = sum(float(r["wall_s"]) for r in data) / 60
            calls = sum(int(r["calls"]) for r in data)
            self.assertEqual(cells[-4], f"{passed}/{len(data)}", config)
            self.assertEqual(cells[-3], f"{minutes:.1f} min", config)
            self.assertEqual(cells[-1], str(calls), config)

if __name__ == "__main__":
    unittest.main()
