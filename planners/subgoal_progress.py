"""Variant C: count subgoals reached in order inside each imagined trajectory, then judge the rest.

For each candidate, walk along z_hat_1..z_hat_H with a local subgoal counter that starts at the real
agent's active subgoal m and advances with the same rule the real agent uses:

    reached g_j  <=>  ||z_hat_t - g_j||^2 < tau * ||g_j - g_{j-1}||^2   for `hold` consecutive blocks

Rank candidates lexicographically:
  1. k = number of subgoals reached in order (more is better);
  2. ||z_hat_H - g_next||^2 / ||g_next - g_{next-1}||^2, where g_next is the first subgoal not reached:
     how far the end of the trajectory still is from where it should head next, relative to that
     subgoal's spacing (smaller is better).

So a candidate that gets through the current subgoal and then keeps heading for the next one beats one
that gets there and hovers. Reaching the final subgoal counts as a reach; after it the residual is the
distance to the final subgoal (stay there).

Planner dict: {"file": "/content/planners/subgoal_progress.py", "cls": "SubgoalProgressPlanner",
               "kwargs": {candidates, generate, execute, tau, hold}}
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scored import ScoredPlanner  # noqa: E402

REACH_WEIGHT = 1e4  # one more subgoal reached always beats any residual difference (residual clamped below)
RESIDUAL_CAP = 1e3


def progress_cost(pred, goals, gap, start, tau, hold=1):
    """pred (N, H, D), goals (M, D), gap (M,) -> cost (N,), reached k (N,), residual (N,).

    Pure function of tensors so it can be checked without the models (see _selftest).
    """
    n, horizon, _ = pred.shape
    m_total = len(goals)
    idx = torch.full((n,), start, dtype=torch.long, device=pred.device)     # next subgoal to reach; M = all done
    streak = torch.zeros(n, dtype=torch.long, device=pred.device)
    for t in range(horizon):
        # With hold=1 several subgoals can be passed in one block (like the real agent's while loop).
        for _ in range(m_total if hold == 1 else 1):
            active = idx < m_total
            j = idx.clamp(max=m_total - 1)
            inside = active & ((pred[:, t] - goals[j]).square().sum(-1) < tau * gap[j])
            streak = torch.where(inside, streak + 1, torch.zeros_like(streak))
            advance = streak >= hold
            if not advance.any():
                break
            idx = idx + advance.long()
            streak = torch.where(advance, torch.zeros_like(streak), streak)
    reached = idx - start
    j = idx.clamp(max=m_total - 1)
    scale = gap.clamp(min=1e-3 * float(gap.median()) + 1e-12)                # guard against ~0 spacing
    residual = ((pred[:, -1] - goals[j]).square().sum(-1) / scale[j]).clamp(max=RESIDUAL_CAP)
    return -REACH_WEIGHT * reached.float() + residual, reached, residual


class SubgoalProgressPlanner(ScoredPlanner):
    def __init__(self, policy_path, device="cuda", hold=1, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.hold = hold
        self.last_reached = self.last_residual = None

    @torch.no_grad()
    def score(self, pred):
        cost, self.last_reached, self.last_residual = progress_cost(
            pred, self.goals, self.gap, self.index, self.tau, self.hold)
        self.last_parts = dict(residual=self.last_residual)  # for traces only
        return cost


def _selftest():
    """Toy 2-D check of the ranking: run `python subgoal_progress.py`."""
    goals = torch.tensor([[1., 0.], [2., 0.], [3., 0.]])
    gap = torch.tensor([1., 1., 1.])                     # spacing 1, so "reached" = within sqrt(0.25) = 0.5
    line = lambda xs: torch.tensor([[x, 0.] for x in xs])
    pred = torch.stack([
        line([0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0]),  # reaches g0, then hovers on it
        line([0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.0, 2.0]),  # reaches g0 and g1
        line([0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.4, 1.4]),  # reaches g0, then heads part-way to g1
        line([0.1, 0.2, 0.3, 0.4, 0.4, 0.4, 0.4, 0.4]),  # never reaches g0
    ])
    cost, reached, residual = progress_cost(pred, goals, gap, start=0, tau=0.25)
    print("reached ", reached.tolist())
    print("residual", [round(r, 2) for r in residual.tolist()])
    order = cost.argsort().tolist()
    print("ranking (best first):", order)
    assert reached.tolist() == [1, 2, 1, 0], reached
    assert order == [1, 2, 0, 3], order
    print("hold=2 reached", progress_cost(pred, goals, gap, start=0, tau=0.25, hold=2)[1].tolist())
    print("self-test passed")


if __name__ == "__main__":
    _selftest()
