"""Pre-flight check for tools/eval.sh: fail BEFORE a run if evaluate.py could not save its output JSON.

evaluate.py names each report after the full config; a filename over 255 bytes crashes it after all episodes
have run, and the result is lost (its summary is printed only after the save). This reproduces evaluate.py's
naming exactly (same tag() function) for every config / sample seed.

    python tools/check_names.py --start-seed 100000 --scenes 24 --sample-seeds 0 --configs '{...}' ...
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.planning.evaluate import tag  # noqa: E402

CHECKPOINT = Path("checkpoints/policy/df-smwm-c1-sigma04/policy.pt")
WM = Path("checkpoints/jepa/smwm-c3/model.pt")
LIMIT = 250  # filesystem limit is 255 bytes incl. ".json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start-seed", type=int, required=True)
    p.add_argument("--scenes", type=int, required=True)
    p.add_argument("--sample-seeds", type=int, nargs="+", required=True)
    p.add_argument("--goals", type=Path, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--configs", nargs="+", required=True)
    a = p.parse_args()
    bad = 0
    for config in map(json.loads, a.configs):
        for s in a.sample_seeds:
            name = (f"{CHECKPOINT.parent.name}.{CHECKPOINT.stem}.goal.{tag(config)}.{a.split}-t4"
                    f".wm-{WM.parent.name}-{WM.stem}.{a.goals.parent.name}.seed{a.start_seed}-n{a.scenes}-h1795")
            if s:
                name += f".sample{s}"
            n = len((name + ".json").encode())
            if n > LIMIT:
                bad += 1
                print(f"FILENAME TOO LONG ({n} bytes) for config {config}", file=sys.stderr)
    if bad:
        sys.exit("aborting before the run: shorten the agent path or parameter names (see planners/short.py)")


if __name__ == "__main__":
    main()
