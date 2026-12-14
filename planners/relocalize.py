"""Variant R: subgoal re-localization. Same scoring as the baseline; only the subgoal index logic changes.

The baseline only ever advances its subgoal index forward, one step at a time, once the current latent is
within tau of the active subgoal. The subgoals come from a scripted run, so when the real episode diverges
from that script (picks a different box first, drops a box, is faster or slower) the active subgoal can become
unreachable and the agent hovers in front of it for the rest of the episode (see results/videos/100137_C.mp4).

R keeps the baseline's forward rule and adds a re-localization step after it: among the subgoals in a window
[index - back, index + ahead], measure the normalized distance d_j = ||z - g_j||^2 / ||g_j - g_{j-1}||^2.
If another subgoal is clearly closer than the active one (d_j < margin * d_index) for `patience` consecutive
decisions, jump to it. Jumping forward skips subgoals the scene has already moved past; jumping back lets
the agent redo a step after a drop. Uses only the camera latent and the given subgoals: no extra compute
beyond a few vector distances.

Planner dict / evaluate.py config: {"agent": "planners.relocalize:RelocalizePlanner",
    "candidates": 16, "generate": 16, "execute": 1, "tau": 0.25, "back": 2, "ahead": 3, "margin": 0.7, "patience": 4}
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scored import ScoredPlanner  # noqa: E402


class RelocalizePlanner(ScoredPlanner):
    def __init__(self, policy_path, device="cuda", back=2, ahead=3, margin=0.7, patience=4, skip_reached=False,
                 dwell=0, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.back, self.ahead, self.margin, self.patience = back, ahead, margin, patience
        # dwell: after any subgoal change (tau switch or R jump) keep the index fixed for this many decisions.
        # The demo needed 16 decisions per subgoal; a change right after another one is most likely a false switch.
        self.dwell = dwell
        # skip_reached: never jump back to an earlier subgoal the latent is still within tau of. The forward rule
        # would re-advance past it on the next step, so such a jump only makes the index flicker.
        self.skip_reached = skip_reached

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.candidate_goal, self.streak, self.jumps = None, 0, []
        self.since_change = 10 ** 9  # no dwell at the start of the episode

    @torch.no_grad()
    def goal_index(self, z):
        if self.since_change < self.dwell:  # recently changed: hold the subgoal
            self.since_change += 1
            return self.index
        before = self.index
        self._track(z)
        self.since_change = 0 if self.index != before else self.since_change + 1
        return self.index

    def _track(self, z):
        super().goal_index(z)  # baseline forward rule first
        m = len(self.goals)
        lo, hi = max(0, self.index - self.back), min(m - 1, self.index + self.ahead)
        idx = torch.arange(lo, hi + 1, device=z.device)
        d = (z - self.goals[idx]).square().sum(-1) / self.gap[idx].clamp(min=1e-6)
        d_now = d[self.index - lo]
        if self.skip_reached:
            d = torch.where((idx < self.index) & (d < self.tau), torch.full_like(d, float("inf")), d)
        best = int(idx[d.argmin()])
        if best != self.index and d.min() < self.margin * d_now:
            self.streak = self.streak + 1 if best == self.candidate_goal else 1
            self.candidate_goal = best
            if self.streak >= self.patience:
                self.jumps.append((self.index, best))
                self.index = best
                self.candidate_goal, self.streak = None, 0
        else:
            self.candidate_goal, self.streak = None, 0
        return self.index
