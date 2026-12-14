"""Render videos of chosen scenes for one or more planner configs, using evaluate.py's own episode loop.
Each video shows the two wrist cameras on top and the planner's current subgoal below.

    python tools/render.py --scenes 100038 100164 --configs baseline C --out results/videos
Config names are the ones in tools/eval.sh (read from there, so the two never disagree).
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so workers can import planners.*
from assignment.training.planning import evaluate as ev  # noqa: E402

POLICY = "checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
WM = "checkpoints/jepa/smwm-c3/model.pt"
GOALS = "dataset/goals/scripted-val300-every80/goals.npz"


def eval_sh_configs():
    """Config per name exactly as tools/eval.sh builds it: its [name]=json table, else a planners/presets.py preset."""
    text = (Path(__file__).parent / "eval.sh").read_text()
    run = re.search(r"run='(.*)'", text).group(1)
    out = {}
    for name, body in re.findall(r"\[(\w+)\]=(\S+)", text):
        body = body.strip("'\"").replace("$run", run).replace('\\"', '"')
        out[name] = json.loads(body)
    from planners import presets
    for name in presets.PRESETS:
        out.setdefault(name, json.loads(f'{{"agent":"planners.presets:{name}",{run}}}'))
    return out


def keep_old(path):
    """Never overwrite: move an existing file to <dir>/old/<stem>.<mtime>.<ext> first."""
    if path.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(path.stat().st_mtime))
        old = path.parent / "old" / f"{path.name.split('.')[0]}.{stamp}.{'.'.join(path.name.split('.')[1:])}"
        old.parent.mkdir(parents=True, exist_ok=True)
        path.replace(old)


def traced_episode(job):
    """evaluate.run_episode with the planner's decision trace switched on; writes <video>.trace.json/.npz."""
    # The variant planners import `scored` as a top-level module (sys.path trick kept from Colab), so the
    # worker can hold two copies of it: planners.scored (baseline) and scored (variants). Flag both.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planners"))
    import scored as top_scored
    from planners import scored as pkg_scored
    mods = (pkg_scored, top_scored)
    for m in mods:
        m.ScoredPlanner.TRACE, m.LAST_AGENT = True, None
    # Simulator ground truth per env step, for offline analysis only: recorded here around env.step,
    # never passed to the agent (the agent only ever receives camera frames).
    from assignment.training.data.signals import row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv
    truth = dict(placed=[], count=[], grasp=[], lifted=[], ground=[])
    orig_step = StackTaskEnv.step

    def step(env, action):
        out = orig_step(env, action)
        info, row = out[-1], env.env.history[-1]
        truth["placed"].append(info["placed"]), truth["count"].append(info.get("count", 0))
        truth["ground"].append(info["ground"])
        truth["grasp"].append(bool((row_hand_parts(row)[0] >= 2).any()))
        truth["lifted"].append(bool((row_lifted(row) & ~env.members).any()))
        return out

    StackTaskEnv.step = step
    try:
        result = ev.run_episode(job)
    finally:
        StackTaskEnv.step = orig_step
    agent = next((m.LAST_AGENT for m in mods if m.LAST_AGENT is not None), None)
    video = Path(job[7])
    if agent is not None and getattr(agent, "trace", None):
        def stack(v):  # candidate counts can vary per decision (I, J): pad to the largest with NaN
            if not isinstance(v, list):
                return v
            n = max(len(x) for x in v)
            pad = lambda x: np.concatenate([x, np.full((n - len(x),) + x.shape[1:], np.nan, x.dtype)]) \
                if x.ndim and len(x) < n else x
            return np.stack([pad(x) for x in v])
        arrays = {k: stack(v) for k, v in agent.trace_arrays.items() if len(v)}
        arrays.update({f"sim_{k}": np.asarray(v, dtype=np.int8) for k, v in truth.items()})  # per env step
        trace_json, trace_npz = video.with_suffix(".trace.json"), video.with_suffix(".trace.npz")
        keep_old(trace_json), keep_old(trace_npz)
        trace_json.write_text(json.dumps(dict(config=job[3], result=result, tau=agent.tau,
                                              decisions=agent.trace)))
        np.savez_compressed(trace_npz, **arrays)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=int, nargs="+", required=True)
    p.add_argument("--configs", nargs="+", default=["baseline"])
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/videos"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--horizon", type=int, default=1795, help="only for quick smoke tests; evaluation uses 1795")
    args = p.parse_args()
    os.environ["MUJOCO_GL"] = "egl"
    table = eval_sh_configs()
    task = dict(target_count=4, horizon=args.horizon, terminate_on_ground=False)
    jobs, names = [], []
    for c in args.configs:
        cfg = dict(table[c])
        # Same behaviour as the course GoalPlanningAgent, but with the decision trace available.
        cfg.setdefault("agent", "planners.scored:ScoredPlanner")
        for s in args.scenes:
            video = args.out / f"{s}_{c}.mp4"
            keep_old(video)
            jobs.append(("goal", POLICY, WM, cfg, s, task, 128, str(video), GOALS, args.sample_seed))
            names.append(video)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(min(args.workers, len(jobs)), mp_context=ctx, initializer=ev.init_worker,
                             initargs=(ctx.Value("i", 0), [0])) as pool:
        for video, r in zip(names, pool.map(traced_episode, jobs)):
            print(f"{video}  placed {r['max_placed']}  first placement step {r['first_placement_step']}  "
                  f"subgoal {r.get('goal_index')}/{r.get('goals')}", flush=True)
    # VS Code and Windows players need H.264 in yuv420p; re-encode in place if ffmpeg is available.
    for v in names:
        tmp = v.with_suffix(".tmp.mp4")
        if subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(v), "-c:v", "libx264", "-pix_fmt",
                           "yuv420p", "-vf", "scale=iw*3:ih*3:flags=neighbor", str(tmp)]).returncode == 0:
            tmp.replace(v)


if __name__ == "__main__":
    main()
