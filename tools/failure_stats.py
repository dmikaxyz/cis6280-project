"""Classify what happens physically in traced episodes, from the simulator truth render.py records (analysis only).

    python tools/failure_stats.py results/videos/*.trace.json

Per planner, summed over its episodes:
  grasps     grasp onsets (hand closes on a box)
  lifts      lift onsets (a box not in the stack leaves the ground)
  placed+    placements (stacked-box count goes up)
  placed-    losses (stacked-box count goes down: stack knocked over or a box pulled off)
  drops      lifts that end without a placement before the next lift
  no-grasp   fraction of the episode with no box in the hand
  stalls     episodes that place nothing after their last placement for > 60 s while time remains
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def onsets(x):
    x = np.asarray(x).astype(int)
    return np.flatnonzero(np.diff(x) > 0) + 1


def episode(path):
    t = json.loads(Path(path).read_text())
    a = np.load(Path(path).with_suffix(".npz"))
    placed, grasp, lifted = a["sim_placed"].astype(int), a["sim_grasp"], a["sim_lifted"]
    # ignore changes of the stacked count that revert within 1 s (10 env steps): contact flicker, not a real event
    placed = np.array([np.bincount(placed[max(0, i - 5):i + 5]).argmax() for i in range(len(placed))])
    d = np.diff(placed)
    ups, downs = np.flatnonzero(d > 0) + 1, np.flatnonzero(d < 0) + 1
    lifts = onsets(lifted)
    drops = 0
    for i, s in enumerate(lifts):
        e = lifts[i + 1] if i + 1 < len(lifts) else len(placed)
        drops += not np.any((ups >= s) & (ups < e))
    last = ups[-1] if len(ups) else 0
    stall = (len(placed) - last) > 600 and t["result"]["max_placed"] < 4  # 600 env steps = 60 s
    return dict(grasps=len(onsets(grasp)), lifts=len(lifts), up=len(ups), down=len(downs), drops=drops,
                nograsp=float(1 - np.mean(grasp)), stall=int(stall), peak=t["result"]["max_placed"],
                final=int(placed[-1]))


by = defaultdict(list)
for p in sys.argv[1:]:
    if Path(p).with_suffix(".npz").exists():
        by[Path(p).name.split("_", 1)[1].split(".")[0]].append(episode(p))
print(f"{'planner':9} {'eps':>3} {'grasps':>6} {'lifts':>5} {'placed+':>7} {'placed-':>7} {'drops':>5} "
      f"{'no-grasp':>8} {'stalls':>6} {'peak':>5} {'final':>5}")
for n, rows in sorted(by.items()):
    s = {k: sum(r[k] for r in rows) for k in rows[0]}
    print(f"{n:9} {len(rows):3d} {s['grasps']:6d} {s['lifts']:5d} {s['up']:7d} {s['down']:7d} {s['drops']:5d} "
          f"{np.mean([r['nograsp'] for r in rows]):8.0%} {s['stall']:6d} {s['peak'] / len(rows):5.2f} "
          f"{s['final'] / len(rows):5.2f}")
