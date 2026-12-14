"""Variants I and J: where to spend sampling compute (both on top of DR).

I, adaptive candidate count. The box the policy goes for is decided in a few decisions: at the start and when a new
stage begins. The traces show the 16 candidates collapse to near-identical plans within seconds, so a wrong mode
is often simply not among them. I samples `hi` candidates for `k` decisions at the start of the episode and
whenever the agent reaches a subgoal further than any before (new territory), and `lo` otherwise.
Compute: about lo + (hi - lo) * (fraction of decisions in such windows), reported as agent_s.

J, warm start (as in TD-MPC/TD-MPC2 MPC: re-use the previous solution shifted by one step). The plan chosen at the
last decision, minus the block just executed, competes as one extra candidate. Its missing last block is generated
by the policy itself by inpainting: the diffusion-forcing policy takes a noise level per action token, so the 15
known blocks are held at t = 0 while the last one is denoised from t = 1, in the same batch as the fresh samples
(causal attention: the new block is conditioned on the kept plan). The old plan is kept only if it still scores
best against the new samples, so the planner commits to a mode unless something clearly better appears.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from displacement_relocalize import DisplacementRelocalizePlanner  # noqa: E402


class AdaptiveMixin:
    def __init__(self, policy_path, device="cuda", hi=48, k=8, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.lo, self.hi, self.k = self.candidates, hi, k

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.furthest, self.boost = 0, getattr(self, "k", 0)  # boost the first k decisions

    @torch.no_grad()
    def goal_index(self, z):
        index = super().goal_index(z)
        if index > self.furthest:
            self.furthest, self.boost = index, self.k
        self.candidates = self.hi if self.boost > 0 else self.lo
        self.boost = max(0, self.boost - 1)
        return index


def sample_with_prefix(policy, z, n, steps, n_steps, prefix, generator=None):
    """n fresh samples plus one sample whose first len(prefix) blocks are fixed to `prefix` (inpainting).
    z (1, C, latent) -> (n + 1, steps, A). Euler from t=1 to t=0 like DFPolicy.sample with lag=0."""
    k = len(prefix)
    x = torch.randn(n + 1, steps, policy.cfg.action_dim, device=z.device, generator=generator)
    x[n, :k] = prefix.to(x.dtype)
    known = torch.zeros(n + 1, steps, dtype=torch.bool, device=z.device)
    known[n, :k] = True
    for s in range(n_steps):
        t_now, t_next = 1 - s / n_steps, 1 - (s + 1) / n_steps
        t = torch.full((n + 1, steps), t_now, device=z.device)
        t[known] = 0.0
        v = policy(z.expand(n + 1, -1, -1), x, t).float()
        x = torch.where(known[..., None], x, x + (t_next - t_now) * v)
    return x


class WarmStartMixin:
    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.chosen_plan = None

    def _sample(self, z, n):
        plan = getattr(self, "chosen_plan", None)
        if plan is None or self.lag != 0 or len(plan) != self.generate:
            return super()._sample(z, n)
        return sample_with_prefix(self.policy, z, n, self.generate, self.n_steps, plan[1:], self.generator)


class I(AdaptiveMixin, DisplacementRelocalizePlanner):
    """DR with more candidates where the box choice happens."""


class J(WarmStartMixin, DisplacementRelocalizePlanner):
    """DR + warm start from the previous plan."""


def _selftest():
    class Toy(torch.nn.Module):  # velocity = x - 0: Euler pulls every unknown token toward 0
        cfg = type("cfg", (), {"action_dim": 2})

        def forward(self, z, x, t):
            return x
    prefix = torch.ones(3, 2)
    x = sample_with_prefix(Toy(), torch.zeros(1, 1, 4), 4, 4, 10, prefix, torch.Generator().manual_seed(0))
    print("warm candidate", x[4].tolist())
    assert x.shape == (5, 4, 2) and torch.equal(x[4, :3], prefix) and x[4, 3].abs().max() < x[0, 3].abs().max() + 10
    print("self-test passed")


if __name__ == "__main__":
    _selftest()
