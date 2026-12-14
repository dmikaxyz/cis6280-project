"""Which scene seeds evaluate.py uses: python tools/val_scenes.py START N  -> the first N val-split seeds >= START
(same rule as evaluate.py: scan seeds upward from --start-seed, keep those with scene_split(seed) == 'val')."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.data.signals import scene_split  # noqa: E402

start, n = int(sys.argv[1]), int(sys.argv[2])
seeds, s = [], start
while len(seeds) < n:
    if scene_split(s) == "val":
        seeds.append(s)
    s += 1
print(seeds)
