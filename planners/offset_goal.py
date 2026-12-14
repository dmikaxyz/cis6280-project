"""Variant E: offset-corrected goal. Like D it tolerates a constant offset between the real scene and the demo
(e.g. a different box was used), but it estimates that offset properly instead of assuming the robot is at the
start of the demo segment.

D's cost  alpha*||z_H - g_m||^2 + (1-alpha)*||(z_H - z_now) - (g_m - g_{m-1})||^2  equals (up to a constant) the
distance to the single target  g_m + (1-alpha)*(z_now - g_{m-1}).  That treats z_now as if it sat at g_{m-1} and
asks for a whole segment of motion from there; near the end of a segment (where the agent spends most of its time,
because the index only switches close to g_m) D overshoots toward what comes after g_m (e.g. releasing the box),
and while the index is stuck its target moves with z_now.

E locates z_now on the demo segment g_{m-1} -> g_m:
    a = z_now - g_{m-1},  delta = g_m - g_{m-1},  s = clamp(<a, delta> / ||delta||^2, 0, 1)
    offset e = a - s*delta          (the part of the deviation that is not progress along the demo)
    target   = g_m + beta * e,      cost = ||z_H - target||^2 / gap_m
At s = 0 this is exactly D with alpha = 1 - beta. Near the end of the segment the target stays at goal + offset
(no overshoot), and with a stuck index it stays fixed. Extra compute: a few vector operations per decision.

evaluate.py configs:
  {"agent": "planners.offset_goal:E", "candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "beta": 0.5}
  {"agent": "planners.offset_goal:ER", ..., "beta": 0.5, "back": 2, "ahead": 3, "margin": 0.7, "patience": 4}
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from displacement import DisplacementPlanner, displacement_cost  # noqa: E402
from relocalize import RelocalizePlanner  # noqa: E402


def offset_target(z_now, goal, prev, beta):
    """-> target (D,), progress s, offset e. Pure function (see _selftest)."""
    a, delta = z_now - prev, goal - prev
    s = ((a * delta).sum() / delta.square().sum().clamp(min=1e-12)).clamp(0, 1)
    e = a - s * delta
    return goal + beta * e, s, e


class E(DisplacementPlanner):
    """Uses DisplacementPlanner only for its reset() (which stores prev = g_{m-1} for every m)."""

    def __init__(self, policy_path, device="cuda", beta=0.5, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.beta = beta

    @torch.no_grad()
    def score(self, pred):
        m = self.index
        z_now = self.frames[-1].float()
        goal, gap = self.goals[m].float(), self.gap[m].float().clamp(min=1e-6)
        target, s, e = offset_target(z_now, goal, self.prev[m], self.beta)
        self.last_parts = dict(progress=s, offset=e.square().sum() / gap)  # for traces only
        return (pred[:, -1] - target).square().sum(-1) / gap


class ER(RelocalizePlanner, E):
    """E's score + R's subgoal tracking.  MRO: RelocalizePlanner -> E -> DisplacementPlanner -> ScoredPlanner."""


def _selftest():
    """Toy 2-D check: run `python planners/offset_goal.py`."""
    prev, goal = torch.tensor([0., 0.]), torch.tensor([1., 0.])  # demo segment: +1 in x
    z_now = torch.tensor([0.8, 1.0])                             # 80% through it, with an offset of +1 in y
    target, s, e = offset_target(z_now, goal, prev, 0.5)
    print("E: progress", round(float(s), 2), "offset", e.tolist(), "target", target.tolist())
    assert torch.allclose(target, torch.tensor([1.0, 0.5])) and abs(float(s) - 0.8) < 1e-6
    ends = torch.tensor([[1.0, 0.5],    # stop at goal + half the offset   (E's target)
                         [1.4, 0.5]])   # overshoot past the goal           (D's target g + 0.5*(z_now - prev))
    pred = ends[:, None, :]
    d_cost = displacement_cost(pred, z_now, goal, prev, 1.0, 0.5)
    e_cost = (pred[:, -1] - target).square().sum(-1)
    print("D cost", d_cost.tolist(), "-> picks", int(d_cost.argmin()), "| E cost", e_cost.tolist(),
          "-> picks", int(e_cost.argmin()))
    assert int(d_cost.argmin()) == 1 and int(e_cost.argmin()) == 0
    # at the start of the segment E equals D (alpha = 1 - beta): same target
    t0, _, _ = offset_target(prev + torch.tensor([0., 1.]), goal, prev, 0.5)
    assert torch.allclose(t0, goal + 0.5 * torch.tensor([0., 1.]))
    print("self-test passed")


if __name__ == "__main__":
    _selftest()
