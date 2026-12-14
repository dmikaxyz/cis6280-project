"""Give evaluate.py reports readable names: <name>.s<sample_seed>.json. Contents are never changed.

    python tools/tidy_results.py results/dev/20261214-210000_DR_E     # after a run (eval.sh calls this)
    python tools/tidy_results.py --legacy results/dev                 # old long-named files -> results/dev/legacy/

The name is the planner name we use everywhere (presets in planners/presets.py, or the special configs in
tools/eval.sh), found by matching the config stored inside the report. Files are moved, never deleted; an
existing target is never overwritten (a numeric suffix is added instead).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planners"))
import presets  # noqa: E402

RUN = dict(candidates=16, generate=16, execute=1)
# old agent paths -> the class name used in presets
ALIASES = {"DCR": "DisplacementProgressRelocalizePlanner", "DR": "DisplacementRelocalizePlanner",
           "D": "DisplacementPlanner"}
DEFAULTS = dict(skip_reached=False, dwell=0)  # parameters that did not exist in older configs


def name_of(config):
    cfg = dict(config)
    agent = cfg.pop("agent", None)
    cand = cfg.get("candidates", 16)
    suffix = "" if cand == 16 else str(cand)
    if agent is None:
        return ("baseline" if cand == 16 else f"n{cand}") if cfg.get("tau", .25) == .25 else None
    module, cls = agent.split(":")
    if module == "planners.presets":
        return cls + suffix
    cls = ALIASES.get(cls, cls)
    params = {k: v for k, v in cfg.items() if k not in RUN}
    for name, (base, p) in presets.PRESETS.items():
        if base.__name__ == cls and {**DEFAULTS, **p} == {**DEFAULTS, **params}:
            return name + suffix
    return None


def move(src, dst_dir, name, seed):
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst, i = dst_dir / f"{name}.s{seed}.json", 1
    while dst.exists():
        dst, i = dst_dir / f"{name}.s{seed}.{i}.json", i + 1
    src.rename(dst)
    return dst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--legacy", action="store_true", help="move long-named files from DIR into DIR/legacy/")
    a = p.parse_args()
    for f in sorted(a.dir.glob("*.json")):
        if f.name == "params.json" or not re.search(r"\.seed\d+-n\d+-h\d+", f.name):
            continue  # already tidy
        r = json.loads(f.read_text())
        name = name_of(r["config"])
        if name is None:
            print(f"no name for {r['config']}, left as is: {f.name}")
            continue
        dst = move(f, a.dir / "legacy" if a.legacy else a.dir, name, r.get("sample_seed", 0))
        print(f"{f.name[:60]}...  ->  {dst}")


if __name__ == "__main__":
    main()
