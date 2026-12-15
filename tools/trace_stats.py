"""Per-episode tracking and commitment statistics from render.py traces, grouped by planner.

    python tools/trace_stats.py results/videos/*.trace.json

Per episode (one decision = 5 env steps = 0.5 s):
  switches/min   changes of the active subgoal per minute
  back/min       of those, changes to an earlier subgoal
  flicker/min    returns to a subgoal that was active within the last 10 decisions (A -> B -> A)
  plan change    mean squared difference between the first 4 blocks of the executed plan and the continuation of the
                 previous decision's executed plan (what F's coherence term penalizes; normalized actions)
  placed         peak boxes stacked (simulator truth, analysis only)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def stats(trace_path):
    t = json.loads(Path(trace_path).read_text())
    d = t["decisions"]
    idx = [x["index"] for x in d]
    before = [x.get("index_before", x["index"]) for x in d]
    minutes = len(d) * 0.5 / 60
    sw = [i for i in range(len(d)) if idx[i] != before[i]]
    back = [i for i in sw if idx[i] < before[i]]
    flick = [i for i in sw if idx[i] in idx[max(0, i - 10):i - 1] and idx[i] != before[i]]
    plan = float("nan")
    npz = Path(trace_path).with_suffix(".npz")
    if npz.exists():
        a = np.load(npz)
        if "cand_act" in a.files:
            acts = a["cand_act"].astype(np.float32)  # (T, N, H, A), NaN-padded when N varies
            best = [x.get("best", 0) for x in d][: len(acts)]
            chosen = np.stack([acts[i, b] for i, b in enumerate(best)])  # (T, H, A)
            k = 4
            diffs = [np.nanmean((chosen[i, :k] - chosen[i - 1, 1:k + 1]) ** 2) for i in range(1, len(chosen))]
            plan = float(np.nanmean(diffs))
    return dict(switches=len(sw) / minutes, back=len(back) / minutes, flicker=len(flick) / minutes, plan=plan,
                placed=t["result"]["max_placed"])


def planner_of(path):
    return Path(path).name.split("_", 1)[1].split(".")[0]  # 100035_F.trace.json -> F


by = defaultdict(list)
for p in sys.argv[1:]:
    by[planner_of(p)].append(stats(p))
print(f"{'planner':9} {'eps':>3} {'switches/min':>13} {'back/min':>9} {'flicker/min':>12} {'plan change':>12} {'placed':>7}")
for name, rows in sorted(by.items()):
    m = {k: np.nanmean([r[k] for r in rows]) for k in rows[0]}
    print(f"{name:9} {len(rows):3d} {m['switches']:13.2f} {m['back']:9.2f} {m['flicker']:12.2f} "
          f"{m['plan']:12.4f} {m['placed']:7.2f}")
