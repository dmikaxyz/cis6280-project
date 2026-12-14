"""Variant D: displacement matching. Same subgoal tracking as the baseline; only the candidate score changes.

The baseline scores a candidate by ||z_hat_H - g_m||^2, the distance of its imagined endpoint to the active
subgoal. When the real episode differs from the scripted demo by something no action can undo (the policy,
which never sees the goal, picked a different box; a same-coloured box was used), that distance carries a
constant offset: the subgoal becomes unreachable and the offset drowns the differences between candidates.

The planning horizon (generate=16 blocks x STRIDE 5 = 80 steps) equals the subgoal spacing (goals every 80
steps), so the demo says how its latent moved over exactly one horizon: delta_ref = g_m - g_{m-1}
(g_{-1} = latent of init_frame). D also scores how well the candidate's own movement matches it:

    cost = alpha * ||z_hat_H - g_m||^2 / gap_m  +  (1 - alpha) * ||(z_hat_H - z_now) - delta_ref||^2 / gap_m

A constant offset between the real scene and the demo cancels in the second term: "lift the box the way the
demo lifted its box" scores well even if it is a different box. The first term keeps steering toward the goal.
Once the real latent is already within tau of the active subgoal (only possible on the final one), alpha = 1:
stay there instead of repeating the last movement. Extra compute: a few vector operations per decision.

evaluate.py config: {"agent": "planners.displacement:DisplacementPlanner",
    "candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "alpha": 0.5}
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scored import ScoredPlanner  # noqa: E402


def _sq_l2(a, b):
    return (a - b).square().sum(-1)


def displacement_cost(pred, z_now, goal, prev, gap, alpha, sq=_sq_l2):
    """pred (N, H, D), z_now/goal/prev (D,), gap scalar -> cost (N,). Pure function (see _selftest).
    sq(a, b) = squared distance (squared L2 by default; the planner passes its metric)."""
    end = pred[:, -1]
    endpoint = sq(end, goal)
    disp = sq(end - z_now, goal - prev)
    return (alpha * endpoint + (1 - alpha) * disp) / gap


class DisplacementPlanner(ScoredPlanner):
    def __init__(self, policy_path, device="cuda", alpha=0.5, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.alpha = alpha
        self.prev = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.prev = None
        if self.goals is not None:
            # g_{m-1} for every m, with g_{-1} = init latent (same construction as the baseline's gap).
            init = self._encode(np.asarray(init_frame)[None]).float()
            self.prev = torch.cat([init, self.goals[:-1].float()])

    @torch.no_grad()
    def score(self, pred):
        m = self.index
        z_now = self.frames[-1].float()
        goal, gap = self.goals[m].float(), self.gap[m].float().clamp(min=1e-6)
        at_goal = self.sqdist(z_now, goal) < self.tau * gap
        alpha = 1.0 if at_goal else self.alpha
        end = pred[:, -1]
        self.last_parts = dict(endpoint=self.sqdist(end, goal) / gap,        # for traces only
                               disp=self.sqdist(end - z_now, goal - self.prev[m]) / gap,
                               alpha=torch.tensor(alpha))
        return displacement_cost(pred, z_now, goal, self.prev[m], gap, alpha, self.sqdist)


def _selftest():
    """Toy 2-D check: run `python planners/displacement.py`."""
    prev, goal = torch.tensor([0., 0.]), torch.tensor([1., 0.])   # demo moves +1 in x
    z_now = torch.tensor([0., 1.])                                # real scene carries an offset of +1 in y
    ends = torch.tensor([[1., 1.],     # moves like the demo, keeps the offset
                         [0., 1.],     # stays put
                         [0., 0.]])    # removes the offset but does not move in x
    pred = ends[:, None, :].expand(-1, 4, -1)
    base = (pred[:, -1] - goal).square().sum(-1)
    print("baseline endpoint cost", base.tolist())                # [1, 2, 1]: mover tied with offset-remover
    for a in (0.0, 0.5):
        c = displacement_cost(pred, z_now, goal, prev, 1.0, a)
        print(f"alpha={a} cost", c.tolist(), "best", int(c.argmin()))
        assert int(c.argmin()) == 0, c
    print("self-test passed")


if __name__ == "__main__":
    _selftest()
