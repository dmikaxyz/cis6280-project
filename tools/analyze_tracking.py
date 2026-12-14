"""Replay subgoal-tracking rules offline on rendered traces and check them against the simulator's truth.

    python tools/analyze_tracking.py results/videos/*_DR15.trace.json

For each trace we take the real latent at every decision (trace npz "z") and replay several trackers
(the baseline tau rule + R re-localization with different distance normalizations and windows). Each subgoal j
has a demo stage = number of boxes the scripted demo had placed by that subgoal (from goals.npz steps/sub_steps);
a tracker is "on stage" at a decision when its subgoal's stage equals the number of boxes really placed then
(sim ground truth recorded by render.py). Analysis only: none of this information is available to the agent.

Caveat: replay is counterfactual for tracking only. The real trajectory was produced while the agent followed
its own (recorded) subgoal; a different tracker would also have changed the actions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

GOALS = "dataset/goals/scripted-val300-every80/goals.npz"
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "planners"))
from hmm import hmm_step, transition_matrix  # noqa: E402


def demo_stages(goals, scene):
    i = int(np.where(goals["seeds"] == scene)[0][0])
    n = int(goals["sub_count"][i])
    steps, sub = goals["steps"][i], goals["sub_steps"][i, :n]
    return np.array([int(((steps >= 0) & (steps <= s)).sum()) for s in sub])


def sqd(a, b, metric):
    d = a - b
    return (d ** 2).sum(-1) if metric == "l2" else np.abs(d).sum(-1) ** 2


def replay_hmm(z, g, init, gap, temp=0.5, metric="l2", **p):
    """Index sequence of G's HMM tracker (same hmm_step as the planner)."""
    states = np.concatenate([init, g])
    if metric != "l2":
        gap = sqd(g, np.concatenate([init, g[:-1]]), metric)
    sgap = np.maximum(np.concatenate([gap[:1], gap]), 1e-6)
    log_t = transition_matrix(len(states), **p)
    logb = np.full(len(states), -np.inf)
    logb[0] = 0.0
    out, jumps, prev = [], [], 0
    for t, zt in enumerate(z):
        logb = hmm_step(logb, log_t, sqd(zt, states, metric) / sgap, temp)
        idx = min(int(logb.argmax()), len(g) - 1)
        if idx != prev:
            jumps.append((t, prev, idx))
        prev = idx
        out.append(idx)
    return np.array(out), jumps


def replay(z, g, gap, tau=0.25, norm="gap", back=2, ahead=3, margin=0.7, patience=4, reloc=True,
           skip_reached=False, dwell=0, metric="l2", init=None, hmm=None):
    """Index sequence of baseline forward rule (+ optional R) on real latents z (T, D)."""
    if hmm is not None:
        return replay_hmm(z, g, init, gap, metric=metric, **hmm)
    if metric != "l2":
        gap = sqd(g, np.concatenate([init, g[:-1]]), metric)
    m_total, index, cand, streak, out, jumps = len(g), 0, None, 0, [], []
    scale = gap if norm == "gap" else np.full_like(gap, np.median(gap))
    since = 10 ** 9
    for t, zt in enumerate(z):
        if since < dwell:
            since += 1
            out.append(index)
            continue
        before = index
        d_raw = sqd(zt, g, metric)
        while index < m_total - 1 and d_raw[index] < tau * gap[index]:
            index += 1
        if reloc:
            lo, hi = max(0, index - back), min(m_total - 1, index + ahead)
            d = d_raw[lo:hi + 1] / np.maximum(scale[lo:hi + 1], 1e-6)
            if skip_reached:
                reached = (np.arange(lo, hi + 1) < index) & (d_raw[lo:hi + 1] < tau * gap[lo:hi + 1])
                d = np.where(reached, np.inf, d)
            best = lo + int(d.argmin())
            if best != index and d.min() < margin * d[index - lo]:
                streak = streak + 1 if best == cand else 1
                cand = best
                if streak >= patience:
                    jumps.append((t, index, best))
                    index, cand, streak = best, None, 0
            else:
                cand, streak = None, 0
        since = 0 if index != before else since + 1
        out.append(index)
    return np.array(out), jumps


VARIANTS = {
    "baseline (no R)":          dict(reloc=False),
    "R gap-norm  -2..+3 (now)": dict(norm="gap", back=2, ahead=3),
    "R gap-norm  -1..+1":       dict(norm="gap", back=1, ahead=1),
    "R raw dist  -2..+3":       dict(norm="raw", back=2, ahead=3),
    "R raw dist  -1..+1":       dict(norm="raw", back=1, ahead=1),
    "R gap-norm  -1..+1 skip":  dict(norm="gap", back=1, ahead=1, skip_reached=True),
    "baseline + dwell 8":       dict(reloc=False, dwell=8),
    "R -2..+3 + dwell 8":       dict(norm="gap", back=2, ahead=3, dwell=8),
    "R -1..+1 skip + dwell 8":  dict(norm="gap", back=1, ahead=1, skip_reached=True, dwell=8),
    "L1 baseline (no R)":       dict(reloc=False, metric="l1"),
    "L1 R -2..+3 (H)":          dict(metric="l1"),
    "HMM temp 0.1":             dict(hmm=dict(temp=0.1)),
    "HMM temp 0.25":            dict(hmm=dict(temp=0.25)),
    "HMM temp 0.5 (G)":         dict(hmm=dict(temp=0.5)),
    "HMM temp 1.0":             dict(hmm=dict(temp=1.0)),
    "HMM temp 0.5 L1":          dict(hmm=dict(temp=0.5), metric="l1"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--jumps", action="store_true", help="list every jump with real vs demo stage")
    a = p.parse_args()
    goals = np.load(GOALS)
    totals = {k: [] for k in VARIANTS}
    for path in a.traces:
        t = json.loads(path.read_text())
        arr = np.load(path.with_suffix(".npz"))
        z, g, gap = arr["z"].astype(np.float64), arr["goals"].astype(np.float64), arr["gap"].astype(np.float64)
        stage = demo_stages(goals, t["result"]["scene_seed"])
        real = arr["sim_placed"][np.minimum(np.arange(len(z)) * 5, len(arr["sim_placed"]) - 1)]
        recorded = np.array([d["index"] for d in t["decisions"]])
        print(f"\n{path.name}: placed {t['result']['max_placed']}, {len(stage)} subgoals, demo stage per subgoal "
              f"{stage.tolist()}")
        print(f"  recorded tracker: on-stage {np.mean(stage[recorded] == real):.0%}, final idx {recorded[-1]}")
        for name, kw in VARIANTS.items():
            idx, jumps = replay(z, g, gap, tau=t["tau"], init=arr["init"].astype(np.float64), **kw)
            on = np.mean(stage[idx] == real)
            ahead_ = np.mean(stage[idx] > real)
            bad = sum(stage[b] != real[tt] for tt, _, b in jumps)
            totals[name].append((on, ahead_, len(jumps), bad))
            print(f"  {name:26} on-stage {on:4.0%}  stage-ahead {ahead_:4.0%}  jumps {len(jumps):3d} "
                  f"(to wrong stage {bad:3d})  final idx {idx[-1]:2d}")
            if a.jumps and kw.get("reloc", True):
                print("     " + ", ".join(f"t{tt / 2:.0f}s {i}->{b} (demo {stage[b]} real {real[tt]})"
                                         for tt, i, b in jumps))
    print("\nmean over traces:")
    for name, rows in totals.items():
        r = np.array(rows, dtype=float)
        print(f"  {name:26} on-stage {r[:, 0].mean():4.0%}  stage-ahead {r[:, 1].mean():4.0%}  "
              f"jumps {r[:, 2].mean():5.1f}  to wrong stage {r[:, 3].mean():5.1f}")


if __name__ == "__main__":
    main()
