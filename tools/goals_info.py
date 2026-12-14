"""Print what a goals.npz covers:  python tools/goals_info.py dataset/goals/*/goals.npz"""
import sys

import numpy as np

seed_sets = {}
for path in sys.argv[1:]:
    seed_sets[path] = set(np.load(path, allow_pickle=True)["seeds"].tolist())
    s = sorted(seed_sets[path])
    print(f"{path}: {len(s)} scenes, seeds {s[0]}..{s[-1]}")
if len(seed_sets) == 2:
    a, b = seed_sets.values()
    print("shared scenes:", len(a & b))
for path in []:
    g = np.load(path, allow_pickle=True)
    info = {k: (g[k].item() if g[k].dtype == object and g[k].ndim == 0 else g[k].shape) for k in g.files}
    print(path)
    for k, v in info.items():
        print(f"  {k}: {v}")
