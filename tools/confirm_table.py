"""Multi-seed comparison against the baseline, averaging repeated runs of the same (planner, scene, sample seed).

    python tools/confirm_table.py results/dev/<run folders...>  [--seeds 0 2 3]

Per planner: mean boxes per sample seed, overall mean, and the paired difference to the baseline over all
(scene, seed) episodes both have (mean ± SE over episodes; repeated runs of an episode are averaged first).
Also prints LaTeX rows for the report."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tidy_results import name_of  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("paths", nargs="+")
ap.add_argument("--seeds", type=int, nargs="*")
a = ap.parse_args()

runs = defaultdict(lambda: defaultdict(list))  # name -> (scene, seed) -> [max_placed, ...]
for p in map(Path, a.paths):
    for f in sorted(p.rglob("*.json")) if p.is_dir() else [p]:
        try:
            r = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if "config" not in r or "episodes" not in r:
            continue
        if a.seeds is not None and r["sample_seed"] not in a.seeds:
            continue
        for e in r["episodes"]:
            runs[name_of(r["config"]) or "?"][(e["scene_seed"], r["sample_seed"])].append(e["max_placed"])

mean = {n: {k: float(np.mean(v)) for k, v in eps.items()} for n, eps in runs.items()}
base = mean.get("baseline", {})
order = sorted(mean, key=lambda n: (n != "baseline", n))
print(f"{'planner':10} {'eps':>4} {'per seed':>22} {'mean':>6} {'Δ vs baseline (paired)':>24}")
rows = []
for n in order:
    eps = mean[n]
    seeds = sorted({k[1] for k in eps})
    per = {s: np.mean([v for k, v in eps.items() if k[1] == s]) for s in seeds}
    m = np.mean(list(eps.values()))
    shared = [k for k in eps if k in base]
    if n != "baseline" and shared:
        d = np.array([eps[k] - base[k] for k in shared])
        delta = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d))
        dtxt = f"{delta[0]:+.2f} ± {delta[1]:.2f} ({delta[2]})"
    else:
        delta, dtxt = None, ""
    print(f"{n:10} {len(eps):4d} {' '.join(f's{s}:{per[s]:.2f}' for s in seeds):>22} {m:6.2f} {dtxt:>24}")
    rows.append((n, len({k[0] for k in eps}), seeds, per, m, delta))

print("\n% LaTeX rows: preset & scenes x seeds & per seed & mean & delta")
for n, ns, seeds, per, m, delta in rows:
    ps = " / ".join(f"{per[s]:.2f}" for s in seeds)
    dl = f"${delta[0]:+.2f}\\pm{delta[1]:.2f}$" if delta else "--"
    print(f"{n} & {ns} $\\times$ {len(seeds)} & {ps} & {m:.2f} & {dl} \\\\")
