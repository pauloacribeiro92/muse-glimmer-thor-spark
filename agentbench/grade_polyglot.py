"""Grade polyglot sessions: restore the original tests, run them offline.

usage: grade_polyglot.py RESULTS_DIR  (e.g. results/polyglot/abl-dual)
Writes grade.json in each exercise dir.
"""
import json, os, shutil, subprocess, sys, tempfile

SUITES = os.environ.get("POLYGLOT_SUITES", "suites/polyglot")
root = sys.argv[1]
for ex in sorted(os.listdir(root)):
    d = os.path.join(root, ex)
    meta = json.load(open(f"{SUITES}/{ex}/meta.json"))
    step = os.path.join(d, "step1")
    src = step if os.path.isdir(step) else os.path.join(d, "work")
    res = {"exercise": ex, "graded_from": os.path.basename(src)}
    with tempfile.TemporaryDirectory() as tmp:
        w = os.path.join(tmp, "w")
        shutil.copytree(src, w, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        for t in meta["tests"]:
            orig = f"{SUITES}/{ex}/base/{t}"
            res["test_modified"] = res.get("test_modified", False) or open(orig).read() != open(os.path.join(w, t)).read()
            shutil.copy(orig, os.path.join(w, t))
        mods = [t[:-3] for t in meta["tests"]]
        cname = f"grade-{os.getpid()}-{ex}"
        cmd = ["timeout", "150", "docker", "run", "--rm", "--init", "--name", cname, "--network", "none", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--pids-limit=120", "--memory=1g", "--cpus=1",
               "--read-only", "--tmpfs", "/tmp:rw,size=64m", "--user", f"{os.getuid()}:{os.getgid()}",
               "-e", "PYTHONDONTWRITEBYTECODE=1", "-w", "/work", "-v", f"{w}:/work:ro",
               "thor-agentbench:1", "timeout", "-s", "KILL", "120", "python", "-m", "unittest", *mods]
        p = subprocess.run(cmd, capture_output=True, text=True)
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
        tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
        res.update(passed=p.returncode == 0, returncode=p.returncode, tail=tail)
    json.dump(res, open(os.path.join(d, "grade.json"), "w"), indent=1)
    print(ex, "PASS" if res["passed"] else "FAIL", "(test edited)" if res["test_modified"] else "", tail[-1:], flush=True)
