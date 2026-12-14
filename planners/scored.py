"""Baseline planner with the candidate-scoring rule pulled out into an overridable `score()` method.

`ScoredPlanner` behaves exactly like the course's `GoalPlanningAgent` (same sampling, world-model rollout,
subgoal switching and execution); subclasses change only how the 16 imagined candidate trajectories
are ranked. This keeps every variant a one-variable change against the baseline.

Load in a worker with planner dict {"file": ".../scored.py", "cls": "ScoredPlanner", ...}.
"""
import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


class ScoredPlanner(GoalPlanningAgent):
    """GoalPlanningAgent whose candidate selection calls `self.score(pred)`.

    pred: (N, H, D) float32 imagined latents for N candidates over H = generate future blocks;
    pred[:, t] is the predicted latent after executing block t+1 of the candidate.
    Available state: self.goals (M, D) subgoal latents, self.index (active subgoal of the real agent),
    self.gap (M,) squared distance of each subgoal from the previous one, self.tau.
    score() returns (N,) costs; the lowest cost wins.
    """

    @torch.no_grad()
    def score(self, pred):
        # Baseline rule: squared distance of the final predicted latent to the active subgoal.
        return (pred[:, -1] - self.goals[self.index]).square().sum(-1)

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError("Call agent.reset(goal_frames, init_frame) before step().")
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames + [z])[-ctx:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)  # advance the real agent's subgoal (same tau rule as the baseline)

        if not self.queue:
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            n = self.candidates
            blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate,
                                        self.n_steps, self.lag, self.generator)
            best = 0
            if n > 1:
                # Pair the C-1 earlier context frames with the blocks executed after them, then the candidates.
                past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_distance = self.score(pred.float())
                best = int(self.last_distance.argmin())
            raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))

        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block
