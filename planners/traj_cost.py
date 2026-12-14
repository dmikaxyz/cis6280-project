"""Variant A: score the whole imagined trajectory instead of only its final latent.

cost_n = sum_t w_t ||z_hat_t^(n) - g_m||^2 / sum_t w_t,  w_t = decay^t  (decay=1: plain mean)

Prefers candidates that get close to the active subgoal early and stay there. Early predictions are the
most accurate (world-model error compounds) and the closest to the one block that is actually executed.
Everything else (sampling, subgoal switching, execute=1) is identical to the baseline.

Planner dict: {"file": "/content/planners/traj_cost.py", "cls": "TrajCostPlanner",
               "kwargs": {candidates, generate, execute, tau, decay}}
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scored import ScoredPlanner  # noqa: E402


class TrajCostPlanner(ScoredPlanner):
    def __init__(self, policy_path, device="cuda", decay=1.0, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.decay = decay

    @torch.no_grad()
    def score(self, pred):
        d = (pred - self.goals[self.index]).square().sum(-1)                   # (N, H)
        w = self.decay ** torch.arange(pred.size(1), device=pred.device, dtype=pred.dtype)
        return (d * w).sum(1) / w.sum()
