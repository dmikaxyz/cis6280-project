"""Summarize evaluate.py reports: one row per planner config (all sample seeds pooled), plus per-seed means,
the compute ratio against the baseline planner, and the paired difference to the baseline on shared episodes.

    python tools/summarize.py results/dev          # or results/official, or several dirs / files
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(paths):
    files = []
    for p in map(Path, paths or ["results"]):
        files += sorted(p.rglob("*.json")) if p.is_dir() else [p]
    runs = defaultdict(dict)  # planner name -> {(scene, sample_seed): episode}
    for f in files:
        r = json.loads(f.read_text())
        if "episodes" not in r:
            continue
        cfg = dict(r["config"])
        short = dict(TrajCostPlanner="A", LookaheadPlanner="B", SubgoalProgressPlanner="C",
                     RelocalizePlanner="R", ProgressRelocalizePlanner="CR", DisplacementPlanner="D",
                     DisplacementRelocalizePlanner="DR", DisplacementProgressRelocalizePlanner="DCR")
        name = cfg.pop("agent", "baseline").split(":")[-1]
        name = short.get(name, name)
        extra = {k: v for k, v in cfg.items() if k not in ("candidates", "generate", "execute", "tau")}
        default = dict(candidates=16, generate=16, execute=1, tau=0.25)
        core = {k: cfg[k] for k in default if k in cfg and cfg[k] != default[k]}  # only non-default
        if core:
            name += " " + ",".join(f"{k}={v}" for k, v in sorted(core.items()))
        if extra:
            name += " " + ",".join(f"{k}={v}" for k, v in sorted(extra.items()))
        for e in r["episodes"]:
            runs[name][(e["scene_seed"], r["sample_seed"])] = e
    return runs


def main():
    runs = load(sys.argv[1:])
    base = next((v for k, v in runs.items() if k == "baseline"), {})
    base_agent = np.mean([e["agent_s"] for e in base.values()]) if base else None
    print(f"{'planner':38} {'eps':>4} {'mean boxes':>12} {'>=1':>5} {'>=2':>5} {'>=3':>5} {'4':>5} "
          f"{'per seed':>18} {'agent_s':>8} {'ratio':>6} {'Δ vs base (paired)':>20} {'subgoals':>9}")
    for name, eps in sorted(runs.items(), key=lambda kv: kv[0] != "baseline"):
        placed = np.array([e["max_placed"] for e in eps.values()])
        se = placed.std(ddof=1) / np.sqrt(len(placed)) if len(placed) > 1 else 0
        seeds = sorted({k[1] for k in eps})
        per_seed = " ".join(f"{np.mean([e['max_placed'] for k, e in eps.items() if k[1] == s]):.2f}" for s in seeds)
        agent = np.mean([e["agent_s"] for e in eps.values()])
        ratio = f"{agent / base_agent:.2f}x" if base_agent else "-"
        shared = [k for k in eps if k in base]
        if name != "baseline" and shared:
            d = np.array([eps[k]["max_placed"] - base[k]["max_placed"] for k in shared])
            delta = f"{d.mean():+.2f} ± {d.std(ddof=1) / np.sqrt(len(d)):.2f} ({len(d)})"
        else:
            delta = ""
        pct = lambda k: f"{100 * (placed >= k).mean():.0f}%"
        # how far through its subgoal list the real agent got (final goal_index / number of subgoals)
        frac = [e["goal_index"] / e["goals"] for e in eps.values() if e.get("goals")]
        sub = f"{100 * np.mean(frac):.0f}%" if frac else "-"
        name = name if len(name) <= 38 else name[:35] + "..."
        print(f"{name:38} {len(placed):4d} {placed.mean():6.3f} ±{se:.2f} {pct(1):>5} {pct(2):>5} {pct(3):>5} {pct(4):>5} "
              f"{per_seed:>18} {agent:8.1f} {ratio:>6} {delta:>20} {sub:>9}")


if __name__ == "__main__":
    main()
