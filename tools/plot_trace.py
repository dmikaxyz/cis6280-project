"""Figure: active subgoal and simulator box count over one episode, for several planners on the same scene.

    python tools/plot_trace.py results/videos/100137_baseline.trace.json results/videos/100137_F.trace.json \
        --out report/figures/trace_100137.pdf

Top of each panel: the planner's active subgoal index per decision. Bottom: boxes stacked in the goal zone
(simulator truth, recorded by render.py for analysis only) and the steps at which the scripted demonstration placed
its boxes (from goals.npz via the trace result)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("traces", nargs="+", type=Path)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

fig, axes = plt.subplots(len(a.traces), 1, figsize=(7, 2.1 * len(a.traces)), sharex=True, squeeze=False)
for ax, path in zip(axes[:, 0], a.traces):
    t = json.loads(path.read_text())
    d = t["decisions"]
    sec = np.array([x["t"] for x in d]) * 0.5
    ax.step(sec, [x["index"] for x in d], where="post", color="#3b6ea8", lw=1.2, label="subgoal the planner steers towards")
    ax.set_ylabel("subgoal", color="#3b6ea8")
    if t["result"].get("goals"):
        ax.set_ylim(-0.5, t["result"]["goals"] - 0.5)  # same scale in every panel: all subgoals of the scene
    npz = path.with_suffix(".npz")
    if npz.exists():
        arr = np.load(npz)
        if "sim_placed" in arr.files:
            placed = arr["sim_placed"]
            ax2 = ax.twinx()
            ax2.step(np.arange(len(placed)) / 10, placed, where="post", color="#c0504d", lw=1.4,
                     label="boxes stacked (simulator)")
            ax2.set_ylim(-0.4, 4.2)  # red zero sits a little above blue zero so the lines do not overlap
            ax2.set_yticks(range(5))
            ax2.set_ylabel("boxes", color="#c0504d")
            if ax is axes[0, 0]:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, frameon=False)
    name = path.name.split("_", 1)[1].split(".")[0]
    n = t["result"]["max_placed"]
    ax.set_title(f"{name}: scene {path.name.split('_')[0]}, peak {n} box{'' if n == 1 else 'es'} stacked", fontsize=9,
                 loc="left")
axes[-1, 0].set_xlabel("time [s] (one decision = 0.5 s)")
fig.tight_layout()
a.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out)
print("wrote", a.out)
