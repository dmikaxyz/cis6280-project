"""Summarize a decision trace written by tools/render.py.

    python tools/trace_summary.py results/videos/100183_DR.trace.json            # timeline of subgoal changes
    python tools/trace_summary.py results/videos/100183_DR.trace.json --every 10 # plus a row every 10 decisions

Columns: t = decision (0.5 s each; video time = t/2 s), idx = active subgoal, d_idx = normalized distance to it
(switch when < tau), nearest = closest subgoal overall and its distance, cost spread / end_spread / act_spread
= how different the 16 candidates were, reached = per-candidate subgoals reached (C/DCR only),
sim = simulator ground truth at that moment (G grasping, L box lifted, pN boxes placed; recorded by render.py
for analysis only, never seen by the agent).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--every", type=int, default=0)
    a = p.parse_args()
    t = json.loads(a.trace.read_text())
    d, r = t["decisions"], t["result"]
    print(f"config {t['config']}\ntau {t['tau']}  placed {r['max_placed']}  stage_steps {r['stage_steps']} "
          f"(decision = step/5)  final subgoal {r.get('goal_index')}/{r.get('goals')}  decisions {len(d)}")
    print("fields per decision:", " ".join(sorted(set().union(*map(set, d)))) if d else "-")
    npz = a.trace.with_suffix(".npz")  # X.trace.json -> X.trace.npz
    sim = {}
    if npz.exists():
        arr = np.load(npz)
        print("arrays", {k: v.shape for k, v in arr.items()})
        sim = {k[4:]: arr[k] for k in arr.files if k.startswith("sim_")}
    print(f"\n{'t':>4} {'video':>6} {'idx':>4} {'d_idx':>7} {'nearest':>10} {'cost min..max':>16} "
          f"{'end_spr':>8} {'act_spr':>8} {'sim':>8}  event")
    placed_at = {s // 5: i + 1 for i, s in enumerate(r["stage_steps"])}
    for i, x in enumerate(d):
        changed = x["index"] != x["index_before"]
        event = []
        if changed:
            event.append(("R jump" if x["relocalized"] else "switch") + f" {x['index_before']}->{x['index']}")
        for s in range(x["t"] - 1, x["t"] + 1):
            if s in placed_at:
                event.append(f"BOX {placed_at.pop(s)} placed")
        if not (event or (a.every and i % a.every == 0) or i == len(d) - 1):
            continue
        dall = np.array(x["d_all"])
        near = int(dall.argmin())
        cost = x.get("cost", [float("nan")])
        s = min(x["t"] * 5, len(sim["placed"]) - 1) if sim else None  # env step of this decision
        state = (("G" if sim["grasp"][s] else "-") + ("L" if sim["lifted"][s] else "-")
                 + f" p{sim['placed'][s]}") if sim else ""  # G = grasping, L = box lifted, p = boxes placed
        print(f"{x['t']:4d} {x['t'] / 2:5.1f}s {x['index']:4d} {dall[x['index']]:7.3f} {near:3d}:{dall[near]:6.3f} "
              f"{min(cost):7.2f}..{max(cost):7.2f} {x.get('end_spread', float('nan')):8.3f} "
              f"{x.get('act_spread', float('nan')):8.3f} {state:>8}  {'; '.join(event)}"
              + (f"  reached {x['reached']}" if "reached" in x and changed else ""))


if __name__ == "__main__":
    main()
