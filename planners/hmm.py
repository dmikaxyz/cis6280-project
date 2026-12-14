"""Variant G: subgoal tracking as a hidden Markov model (forward filtering), with D's displacement score.

The baseline's tau rule and R's re-localization are hand-made heuristics on the distance to single subgoals; the
traces showed false switches ("box placed" when it was not), flickering, and getting stuck. Following the idea of
ordered temporal alignment to a demonstration (e.g. ORCA, arXiv 2502.05397), G keeps a belief over "which demo
state the scene is in" and updates it every decision:

  states   s = 0 (initial frame), s = j+1 (subgoal j reached), j = 0..M-1
  predict  b <- b @ T          T: stay, +1 (p_fwd ~ 1/16: the demo spent 16 decisions per subgoal), +2 (rare skip),
                               -1 (rare step back after a drop)
  update   b <- b * exp(-d_s / temp),  d_s = ||z - state_s||^2 / gap_s  (same normalized distance as the tau rule)
  target   index = min(argmax_s b, M-1)   (in state s the next subgoal to aim for is g_s)

A single noisy frame cannot move the belief far (it has to beat the transition prior), a consistent change moves it
within a few decisions, and a false advance is undone as soon as earlier states explain the frames better.
Uses only the camera latent and the given subgoals; cost: a 20x20 matrix-vector product per decision.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from displacement import DisplacementPlanner  # noqa: E402


def transition_matrix(n, p_fwd=1 / 16, p_skip=0.005, p_back=0.01):
    t = np.zeros((n, n))
    for s in range(n):
        if s + 1 < n:
            t[s, s + 1] = p_fwd
        if s + 2 < n:
            t[s, s + 2] = p_skip
        if s - 1 >= 0:
            t[s, s - 1] = p_back
        t[s, s] = 1 - t[s].sum()
    return np.log(t + 1e-300)


def hmm_step(logb, log_t, d, temp):
    """One forward-filter step in log space. logb (S,), log_t (S, S), d (S,) normalized distances -> new logb."""
    pred = np.logaddexp.reduce(logb[:, None] + log_t, axis=0)
    post = pred - np.asarray(d) / temp
    return post - np.logaddexp.reduce(post)


class HMMTrackerMixin:
    def __init__(self, policy_path, device="cuda", temp=0.5, p_fwd=1 / 16, p_skip=0.005, p_back=0.01, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.temp, self.p = temp, dict(p_fwd=p_fwd, p_skip=p_skip, p_back=p_back)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        if self.goals is not None:
            init = self._encode(np.asarray(init_frame)[None])
            self.states = torch.cat([init, self.goals]).float()                      # (M+1, D)
            self.state_gap = torch.cat([self.gap[:1], self.gap]).float().clamp(min=1e-6)
            n = len(self.states)
            self.log_t = transition_matrix(n, **self.p)
            self.logb = np.full(n, -np.inf)
            self.logb[0] = 0.0

    @torch.no_grad()
    def goal_index(self, z):
        d = (self.sqdist(z.float(), self.states) / self.state_gap).cpu().numpy()
        self.logb = hmm_step(self.logb, self.log_t, d, self.temp)
        self.index = int(min(int(self.logb.argmax()), len(self.goals) - 1))
        return self.index


class G(HMMTrackerMixin, DisplacementPlanner):
    """D's displacement score + HMM subgoal tracking."""


def _selftest():
    n = 4
    log_t = transition_matrix(n)
    logb = np.array([0.0, -np.inf, -np.inf, -np.inf])
    seq = [[0, 1, 2, 3]] * 3 + [[1, 0.05, 1, 2]] * 6 + [[2, 1, 0.05, 1]] + [[1, 0.05, 1, 2]] * 3
    states = []
    for d in seq:
        logb = hmm_step(logb, log_t, np.array(d, float), 0.5)
        states.append(int(logb.argmax()))
    print("states", states)
    assert states[:3] == [0, 0, 0] and states[3] == 0 and states[8] == 1  # needs >1 frame of evidence to move
    assert states[9] == 1                                   # one outlier frame (looks like state 2) does not move it
    print("self-test passed")


if __name__ == "__main__":
    _selftest()
