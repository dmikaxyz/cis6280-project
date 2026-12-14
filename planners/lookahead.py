"""Variant B: pass through the active subgoal, then head for the next one.

cost_n = min_t ||z_hat_t^(n) - g_m||^2 + beta * ||z_hat_H^(n) - g_{m+1}||^2
(the second term is dropped when g_m is the last subgoal)

Rewards candidates that touch the current subgoal at some point and end up moving toward the next,
instead of ones that reach g_m and hover there. beta is a fixed weight; tune it if this helps.

Planner dict: {"file": "/content/planners/lookahead.py", "cls": "LookaheadPlanner",
               "kwargs": {candidates, generate, execute, tau, beta}}
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scored import ScoredPlanner  # noqa: E402


class LookaheadPlanner(ScoredPlanner):
    def __init__(self, policy_path, device="cuda", beta=0.5, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.beta = beta

    @torch.no_grad()
    def score(self, pred):
        m = self.index
        cost = (pred - self.goals[m]).square().sum(-1).min(1).values            # closest approach to g_m
        if m + 1 < len(self.goals):
            cost = cost + self.beta * (pred[:, -1] - self.goals[m + 1]).square().sum(-1)
        return cost
