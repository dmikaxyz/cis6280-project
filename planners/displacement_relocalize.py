"""Variants DR and DCR: displacement scoring (D) combined with subgoal re-localization (R), with or without
C's subgoal-progress ranking.

DR  = D's score + R's subgoal tracking.  MRO: RelocalizePlanner -> DisplacementPlanner -> ScoredPlanner.
DCR = C's lexicographic ranking (number of subgoals reached in order inside the imagined trajectory, with
      `hold`), where the tie-break residual is D's mixed endpoint/displacement cost instead of the endpoint
      distance alone, + R's subgoal tracking.

For a candidate whose imagined trajectory reaches k subgoals, its next target is g_j with j = m + k
(m = real active subgoal). The reference movement for the displacement term is the demo's movement from the
state before the active subgoal to that target, g_j - g_{m-1}, matched against the candidate's movement
z_hat_H - z_now. For k = 0 this is exactly D's score.

evaluate.py configs:
  {"agent": "planners.displacement_relocalize:DisplacementRelocalizePlanner", ..., "alpha": 0.5,
   "back": 2, "ahead": 3, "margin": 0.7, "patience": 4}
  {"agent": "planners.displacement_relocalize:DisplacementProgressRelocalizePlanner", ..., "alpha": 0.5,
   "hold": 2, "back": 2, "ahead": 3, "margin": 0.7, "patience": 4}
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from displacement import DisplacementPlanner  # noqa: E402
from relocalize import RelocalizePlanner  # noqa: E402
from subgoal_progress import REACH_WEIGHT, RESIDUAL_CAP, progress_cost  # noqa: E402


class DisplacementRelocalizePlanner(RelocalizePlanner, DisplacementPlanner):
    """DR: score() from DisplacementPlanner, goal_index()/reset() from RelocalizePlanner (which chains to D's reset)."""


class DisplacementProgressRelocalizePlanner(RelocalizePlanner, DisplacementPlanner):
    def __init__(self, policy_path, device="cuda", hold=2, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.hold = hold

    @torch.no_grad()
    def score(self, pred):
        m, n_goals = self.index, len(self.goals)
        goals, gap = self.goals.float(), self.gap.float()
        _, reached, _ = progress_cost(pred, goals, gap, m, self.tau, self.hold)
        j = (m + reached).clamp(max=n_goals - 1)
        z_now = self.frames[-1].float()
        at_goal = (z_now - goals[m]).square().sum() < self.tau * gap[m]
        alpha = 1.0 if at_goal else self.alpha
        end = pred[:, -1]
        endpoint = (end - goals[j]).square().sum(-1)
        disp = ((end - z_now) - (goals[j] - self.prev[m])).square().sum(-1)
        scale = gap[j].clamp(min=1e-6)
        residual = ((alpha * endpoint + (1 - alpha) * disp) / scale).clamp(max=RESIDUAL_CAP)
        self.last_reached = reached
        self.last_parts = dict(endpoint=endpoint / scale, disp=disp / scale, alpha=torch.tensor(alpha),
                               target=j)  # for traces only
        return -REACH_WEIGHT * reached.float() + residual
