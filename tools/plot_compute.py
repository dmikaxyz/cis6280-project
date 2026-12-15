"""Figure: score vs. compute. Mean boxes against mean agent_s per episode for each planner family at N = 16, 32, 48.

    python tools/plot_compute.py results/dev/<folders> --families baseline:baseline,n32,n48 DR:DR,DR32,DR48 \
        GF:GF,GF32,GF48 --cap 720 --out report/figures/compute.pdf

Only sample seed 0 on the 24 development scenes (the compute curve's protocol); repeated runs of a config are
averaged. Error bars: standard error over episodes."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tidy_results import name_of  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("paths", nargs="+")
ap.add_argument("--families", nargs="+", required=True, help="LABEL:name16,name32,name48")
ap.add_argument("--cap", type=float, help="3x the baseline's agent_s (vertical line)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--skip-timing", nargs="*", default=["results/dev/legacy/baseline.s0.json"],
                help="reports whose agent_s is not comparable (scores still count)")
a = ap.parse_args()

boxes, secs = defaultdict(list), defaultdict(list)
for p in map(Path, a.paths):
    for f in sorted(p.rglob("*.json")) if p.is_dir() else [p]:
        try:
            r = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if "episodes" not in r or r.get("sample_seed", 0) != 0:
            continue
        n = name_of(r["config"])
        boxes[n] += [e["max_placed"] for e in r["episodes"]]
        if str(f) not in a.skip_timing:  # e.g. the first baseline run, timed with 28 workers sharing the GPU
            secs[n] += [e["agent_s"] for e in r["episodes"]]

fig, ax = plt.subplots(figsize=(5.5, 3.4))
for fam in a.families:
    label, names = fam.split(":")
    pts = [(np.mean(secs[n]), np.mean(boxes[n]), np.std(boxes[n], ddof=1) / np.sqrt(len(boxes[n])), n)
           for n in names.split(",") if boxes.get(n) and secs.get(n)]
    if not pts:
        continue
    x, y, e, ns = zip(*pts)
    ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=label)
    for xi, yi, ni in zip(x, y, ns):
        ax.annotate(ni, (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
    print(label, [(n, round(xi), round(yi, 2)) for xi, yi, n in zip(x, y, ns)])
if a.cap:
    ax.axvline(a.cap, color="gray", ls="--", lw=1)
    ax.text(a.cap, ax.get_ylim()[1], " 3x cap", va="top", fontsize=8, color="gray")
ax.set_xlabel("mean agent_s per episode [s]")
ax.set_ylabel("mean boxes stacked")
ax.legend(fontsize=8)
fig.tight_layout()
a.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out)
print("wrote", a.out)
