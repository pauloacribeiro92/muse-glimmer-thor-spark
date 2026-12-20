"""Summarize end-to-end harness sessions into CSV and a markdown table.

usage: summarize_new.py  (reads results/, writes summary/*.csv and summary.md)
"""

import csv
import json
import os
import re
import statistics

R = "results"
os.makedirs("summary", exist_ok=True)


def session(d):
    """Return metrics for one session dir, counting failures at their wall time."""
    p = os.path.join(d, "session.json")
    row = {"ok": os.path.exists(p)}
    events = []
    ev = os.path.join(d, "events.jsonl")
    if os.path.exists(ev):
        events = [json.loads(x) for x in open(ev)]
    calls = [e for e in events if "index" in e]
    row["calls"] = len(calls)
    row["tools"] = sum(len(e.get("tools", [])) for e in calls)
    row["output"] = sum(e.get("output") or 0 for e in calls)
    row["prompt"] = sum(e.get("prompt") or 0 for e in calls)
    row["http_s"] = round(sum(e.get("elapsed") or 0 for e in calls), 3)
    if row["ok"]:
        s = json.load(open(p))
        row["turns_s"] = s["times"]
        row["wall_s"] = round(sum(s["times"]), 3)
        dl = s["delta"]
        row["hits"] = dl["prefix_cache_hits_total"]
        row["queries"] = dl["prefix_cache_queries_total"]
        row["preemptions"] = dl["num_preemptions_total"]
    else:
        f = open(os.path.join(d, "failed")).read() if os.path.exists(os.path.join(d, "failed")) else ""
        m = re.search(r"wall=(\d+)", f)
        row["wall_s"] = float(m.group(1)) if m else None
        row["turns_s"] = [e["seconds"] for e in events if "done" in e]
        row["failure"] = f.splitlines()[-1][:160] if f else "missing"
    if row.get("queries"):
        row["cache_pct"] = round(100 * row["hits"] / row["queries"], 1)
        row["uncached"] = row["queries"] - row["hits"]
    elif row["ok"]:
        # Prefix caching disabled: every prompt token is computed.
        row["cache_pct"] = 0.0
        row["uncached"] = row["prompt"]
    return row


configs = sorted({c for suite in ("polyglot", "visual-three", "visual-ui", "boxoffice") if os.path.isdir(f"{R}/{suite}")
                  for c in os.listdir(f"{R}/{suite}") if ".partial-" not in c})
lines = []

# Polyglot
poly = []
for c in configs:
    base = f"{R}/polyglot/{c}"
    if not os.path.isdir(base):
        continue
    for ex in sorted(os.listdir(base)):
        d = f"{base}/{ex}"
        if ".partial-" in ex:
            continue
        s = session(d)
        g = json.load(open(f"{d}/grade.json")) if os.path.exists(f"{d}/grade.json") else {}
        poly.append({"config": c, "exercise": ex, "passed": g.get("passed"), "test_modified": g.get("test_modified"), **{k: v for k, v in s.items() if k != "turns_s"}})
if poly:
    keys = sorted({k for r in poly for k in r})
    with open("summary/polyglot.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(poly)
    lines += ["## Aider Polyglot, Python (34 exercises)", "",
              "| Config | Passed | Total wall | Median per exercise | Calls | Cache reuse | Uncached prompt tokens | Output tokens | Failed sessions |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in configs:
        rows = [r for r in poly if r["config"] == c]
        if not rows:
            continue
        walls = [r["wall_s"] for r in rows if r["wall_s"] is not None]
        hits = sum(r.get("hits", 0) for r in rows)
        q = sum(r.get("queries", 0) for r in rows)
        lines.append(
            f"| {c} | {sum(bool(r['passed']) for r in rows)}/{len(rows)} | {sum(walls)/60:.1f} min | {statistics.median(walls):.1f} s | "
            f"{sum(r['calls'] for r in rows)} | {100*hits/q if q else 0:.1f}% | {q-hits:,} | {sum(r['output'] for r in rows):,} | {sum(not r['ok'] for r in rows)} |")
    lines.append("")

# Multi-turn builds
for suite in ["visual-three", "visual-ui", "boxoffice"]:
    rows = []
    for c in configs:
        d = f"{R}/{suite}/{c}"
        if not os.path.isdir(d):
            continue
        s = session(d)
        rj = f"{d}/render.json"
        s["render"] = json.load(open(rj)) if os.path.exists(rj) else None
        rows.append({"config": c, **s})
    if not rows:
        continue
    json.dump(rows, open(f"summary/{suite}.json", "w"), indent=1)
    lines += [f"## {suite} (3 turns)", "",
              "| Config | Turn times | Total | Calls | Cache reuse | Uncached prompt tokens | Output tokens | Model HTTP |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        tt = " / ".join(f"{t:.0f}" for t in r["turns_s"])
        lines.append(
            f"| {r['config']} | {tt} s | {r['wall_s'] or 0:.0f} s{'' if r['ok'] else ' (failed)'} | {r['calls']} | {r.get('cache_pct', '-')}% | "
            f"{r.get('uncached', 0):,} | {r['output']:,} | {r['http_s']:.0f} s |")
    lines.append("")

open("summary.md", "w").write("\n".join(lines))
print("\n".join(lines))
