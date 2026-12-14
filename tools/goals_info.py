"""Print what a goals.npz covers:  python tools/goals_info.py dataset/goals/*/goals.npz"""
import sys

import numpy as np

for path in sys.argv[1:]:
    g = np.load(path, allow_pickle=True)
    info = {k: (g[k].item() if g[k].dtype == object and g[k].ndim == 0 else g[k].shape) for k in g.files}
    print(path)
    for k, v in info.items():
        print(f"  {k}: {v}")
