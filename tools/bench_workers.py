"""Find the worker count with the highest throughput for evaluate.py on this machine.

For each count: a fresh process pool (same initializer as evaluate.py), one short warmup batch that loads the
models in every worker, then one timed batch of `count` episodes of --steps control steps (the baseline planner,
first val scenes). Throughput = control steps per second over all episodes together.

    python tools/bench_workers.py --counts 12 16 24 32 48
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor

from assignment.training.planning import evaluate as ev

POLICY = "checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
WM = "checkpoints/jepa/smwm-c3/model.pt"
GOALS = "dataset/goals/scripted-val300-every80/goals.npz"
CONFIG = dict(candidates=16, generate=16, execute=1, tau=0.25)


def gpu_mem_gb():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return float(out.decode().split()[0]) / 1024


def val_seeds(n):
    from assignment.training.data.signals import scene_split
    seeds, s = [], 100000
    while len(seeds) < n:
        if scene_split(s) == "val":
            seeds.append(s)
        s += 1
    return seeds


def jobs(seeds, steps):
    task = dict(target_count=4, horizon=steps, terminate_on_ground=False)
    return [("goal", POLICY, WM, CONFIG, s, task, 128, None, GOALS, 0) for s in seeds]


def bench(count, steps, seeds):
    ctx = mp.get_context("spawn")
    peak, loads, stop = [0.0], [], threading.Event()

    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], gpu_mem_gb())
            loads.append(os.getloadavg()[0])
            time.sleep(1)

    t_load = time.time()
    with ProcessPoolExecutor(count, mp_context=ctx, initializer=ev.init_worker,
                             initargs=(ctx.Value("i", 0), [0])) as pool:
        list(pool.map(ev.run_episode, jobs(seeds[:count], 10)))        # warmup: load models everywhere
        load_s = time.time() - t_load
        threading.Thread(target=monitor, daemon=True).start()
        t0 = time.time()
        res = list(pool.map(ev.run_episode, jobs(seeds[:count], steps)))
        wall = time.time() - t0
        stop.set()
    agent = sum(r["agent_s"] for r in res) / sum(r["seconds"] for r in res)
    return dict(workers=count, wall_s=round(wall, 1), throughput=round(count * steps / wall, 1),
                per_episode=round(steps / wall, 2), agent_share=round(agent, 2), gpu_gb=round(peak[0], 1),
                cpu_load=round(max(loads) if loads else 0, 1), load_s=round(load_s, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--counts", type=int, nargs="+", default=[12, 16, 24, 32, 48])
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--mem-limit-gb", type=float, default=21.5)
    args = p.parse_args()
    os.environ["MUJOCO_GL"] = "egl"
    seeds = val_seeds(max(args.counts))
    print(f"CPUs {os.cpu_count()}, GPU memory in use {gpu_mem_gb():.1f} GB, {args.steps} steps per episode",
          flush=True)
    rows = []
    for count in args.counts:
        if rows:
            per_worker = rows[-1]["gpu_gb"] / rows[-1]["workers"]
            if count * per_worker > args.mem_limit_gb:
                print(f"skip {count}: predicted {count * per_worker:.1f} GB GPU memory > {args.mem_limit_gb}",
                      flush=True)
                continue
        try:
            row = bench(count, args.steps, seeds)
        except Exception as e:  # e.g. CUDA out of memory in a worker
            print(f"{count} workers failed: {type(e).__name__}: {e}", flush=True)
            continue
        rows.append(row)
        print(json.dumps(row), flush=True)
    if rows:
        best = max(rows, key=lambda r: r["throughput"])
        full_h = 900 * 1795 / best["throughput"] / 3600
        print(f"\nbest: {best['workers']} workers, {best['throughput']} steps/s "
              f"-> official run (900 episodes) ~{full_h:.1f} h", flush=True)


if __name__ == "__main__":
    main()
