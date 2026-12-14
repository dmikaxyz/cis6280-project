"""Variant F: backward coherence (after Bidirectional Decoding, Liu et al., ICLR 2025, arXiv 2408.17355).

With execute = 1 the planner re-chooses among 16 fresh policy samples every 0.5 s. Because the policy never sees
the goal and the imagined endpoints of different modes (box A vs box B) score almost the same, the choice can flip
between modes from one decision to the next and the hand dithers in between. BID's "backward coherence" prefers
samples that continue the previously chosen plan.

F adds to the base score a coherence term: the mean squared difference between each candidate's first `coh_k`
action blocks and the previously chosen plan shifted by the one executed block. Both terms are divided by their
median over the candidates so lambda is scale-free:

    cost = base / median(base) + coh * coherence / median(coherence)

The term is dropped right after a subgoal change (the old plan aimed at the previous subgoal) and on the first
decision. Uses only actions the policy already sampled; extra compute is negligible.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from displacement import DisplacementPlanner  # noqa: E402
from displacement_relocalize import DisplacementRelocalizePlanner  # noqa: E402
from hmm import HMMTrackerMixin  # noqa: E402
from scored import ScoredPlanner  # noqa: E402


def coherence(cand, prev_plan, k):
    """cand (N, H, A), prev_plan (H, A) chosen at the last decision -> (N,) mean sq. diff to its continuation."""
    k = min(k, cand.shape[1], prev_plan.shape[0] - 1)
    return (cand[:, :k].float() - prev_plan[1:1 + k].float()).square().mean((1, 2))


def combine(base, coh_term, lam):
    med = lambda x: x.median().clamp(min=1e-8)
    return base / med(base) + lam * coh_term / med(coh_term)


class CoherenceMixin:
    def __init__(self, policy_path, device="cuda", coh=0.5, coh_k=4, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.coh, self.coh_k = coh, coh_k

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.chosen_plan = self.chosen_at_index = None

    @torch.no_grad()
    def score(self, pred):
        base = super().score(pred)
        plan = getattr(self, "chosen_plan", None)
        if plan is None or self.chosen_at_index != self.index or self.coh <= 0:
            return base
        c = coherence(self.cand_blocks, plan, self.coh_k)
        self.last_parts = dict(**(self.last_parts or {}), coherence=c)  # for traces only
        return combine(base, c, self.coh)


class F(CoherenceMixin, DisplacementRelocalizePlanner):
    """DR + backward coherence."""


class K(CoherenceMixin, ScoredPlanner):
    """Coherence only: the baseline's endpoint score and tau rule + backward coherence (ablation of F without D, R)."""


class GF(CoherenceMixin, HMMTrackerMixin, DisplacementPlanner):
    """G (D score + HMM tracker) + backward coherence: F with the HMM tracker instead of the tau rule and R.
    The coherence term is skipped whenever the HMM changed the active subgoal since the last decision."""


def _selftest():
    prev = torch.zeros(16, 3)
    prev[:, 0] = torch.arange(16.)                     # previous plan: moving along x
    cand = torch.stack([torch.arange(1., 17.)[:, None] * torch.tensor([1., 0., 0.]),   # continues it
                        torch.arange(1., 17.)[:, None] * torch.tensor([0., 1., 0.])])  # switches mode
    c = coherence(cand, prev, 4)
    print("coherence", c.tolist())
    assert c[0] < 1e-6 < c[1]
    base = torch.tensor([1.0, 0.95])                   # base score slightly prefers the mode switch
    cost = combine(base, c + torch.tensor([0.1, 0.0]), 0.5)
    print("cost", cost.tolist())
    assert int(cost.argmin()) == 0
    print("self-test passed")


if __name__ == "__main__":
    _selftest()
