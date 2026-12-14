"""Per-scene max_placed of every planner in the given report dirs, side by side (sample seed 0 unless --sample).

    python tools/compare_scenes.py results/dev
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from summarize import load  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="*", default=["results/dev"])
    p.add_argument("--sample", type=int, default=0)
    args = p.parse_args()
    runs = load(args.paths)
    names = sorted(runs, key=lambda n: n != "baseline")
    scenes = sorted({k[0] for eps in runs.values() for k in eps if k[1] == args.sample})
    print("scene   " + " ".join(f"{n[:14]:>14}" for n in names) + "   (first placement step / ground falls)")
    for s in scenes:
        cells, notes = [], []
        for n in names:
            e = runs[n].get((s, args.sample))
            cells.append(f"{e['max_placed'] if e else '-':>14}")
            if e:
                notes.append(f"{e.get('first_placement_step') or '-'}/{e.get('ground_falls', 0)}")
        print(f"{s}  " + " ".join(cells) + "   " + "  ".join(notes))


if __name__ == "__main__":
    main()
