#!/usr/bin/env python3
"""Print Table 2 (speedup over AR and tau, seven tasks, T=0 and T=1) from triad-eval results.

Reads every summary.json under RESULTS. The run directory name gives the method, the temperature and the repeat:
<method>-t<T>[-r<k>], for example ar-t0, triad-t1-r2 (the layout written by scripts/eval_table2.sh). A summary may hold
several tasks. Speedup = method tok/s / AR tok/s at the same temperature. With several repeats the table reports the
best repeat (as in the paper) and, in a second table, the mean; tau is the mean over repeats.

    python scripts/summarize_table2.py results/table2 [--csv out.csv]
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

TASKS = ["gsm8k", "math500", "aime25", "humaneval", "mbpp", "livecodebench", "mt-bench"]
HEAD = ["GSM8K", "MATH-500", "AIME25", "HumanEval", "MBPP", "LCB", "MT-Bench"]
METHODS = ["eagle3", "dflash", "triad"]
NAMES = {"eagle3": "EAGLE-3", "dflash": "DFlash", "triad": "TriAD"}
RUN = re.compile(r"^(?P<method>[a-z0-9]+)-t(?P<t>[01])(?:-r(?P<rep>\d+))?$")


def load(root):
    """runs[(method, T, task)] = list of (tok_s, tau), one per repeat."""
    runs = defaultdict(list)
    files = [Path(d) / "summary.json" for d, _, names in os.walk(root, followlinks=True) if "summary.json" in names]
    for f in sorted(files):
        m = RUN.match(f.parent.name)
        if not m:
            continue
        for task, s in json.loads(f.read_text()).items():
            if task in TASKS and isinstance(s, dict) and "tok_s" in s:
                runs[m["method"], int(m["t"]), task].append((s["tok_s"], s["committed_per_step"]))
    return runs


def table(runs, pick):
    """rows[T][method] = list of (speedup, tau) per task (None when missing), plus the unweighted mean."""
    rows = {}
    for t in (0, 1):
        rows[t] = {}
        for method in METHODS:
            cells = []
            for task in TASKS:
                ar, ours = runs.get(("ar", t, task)), runs.get((method, t, task))
                if not ar or not ours:
                    cells.append(None)
                    continue
                ar_tok = statistics.mean(x[0] for x in ar)
                cells.append((pick([x[0] for x in ours]) / ar_tok, statistics.mean(x[1] for x in ours)))
            if any(cells):
                done = [c for c in cells if c]
                mean = (statistics.mean(c[0] for c in done), statistics.mean(c[1] for c in done)) \
                    if len(done) == len(TASKS) else None
                rows[t][method] = cells + [mean]
    return rows


def show(rows, title):
    print(f"\n{title}\n")
    print("| T | Method | " + " | ".join(HEAD) + " | Avg. |")
    print("|---|---|" + "---|" * (len(HEAD) + 1))
    for t in (0, 1):
        for method, cells in rows[t].items():
            txt = [f"{c[0]:.2f}× / {c[1]:.2f}" if c else "–" for c in cells]
            print(f"| {t} | {NAMES[method]} | " + " | ".join(txt) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results", help="directory with <method>-t<T>[-r<k>]/summary.json runs")
    p.add_argument("--csv", help="also write all numbers to this CSV file")
    a = p.parse_args()
    runs = load(a.results)
    if not runs:
        sys.exit(f"no <method>-t<T>[-r<k>]/summary.json runs under {a.results}")
    reps = {len(v) for k, v in runs.items() if k[0] != "ar"}
    best, mean = table(runs, max), table(runs, statistics.mean)
    show(best, "Speedup over AR / tau (speedup: best of %s repeats, as in Table 2)" % "/".join(map(str, sorted(reps))))
    if reps != {1}:
        show(mean, "Speedup over AR / tau (speedup: mean over repeats)")
    print("\nAR tok/s: " + ", ".join(
        f"T={t} {task} {statistics.mean(x[0] for x in runs[('ar', t, task)]):.1f}"
        for t in (0, 1) for task in TASKS if ("ar", t, task) in runs))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["T", "method", "task", "speedup_best", "speedup_mean", "tau", "repeats"])
            for t in (0, 1):
                for method in best[t]:
                    for i, task in enumerate(TASKS + ["avg"]):
                        b, m = best[t][method][i], mean[t][method][i]
                        n = len(runs.get((method, t, task), [])) if task != "avg" else ""
                        w.writerow([t, method, task] + ([f"{b[0]:.4f}", f"{m[0]:.4f}", f"{b[1]:.4f}", n] if b else ["", "", "", n]))


if __name__ == "__main__":
    main()
