"""Baseline planner with the candidate-scoring rule pulled out into an overridable `score()` method.

`ScoredPlanner` behaves exactly like the course's `GoalPlanningAgent` (same sampling, world-model rollout,
subgoal switching and execution); subclasses change only how the 16 imagined candidate trajectories
are ranked. This keeps every variant a one-variable change against the baseline.

Tracing: with ScoredPlanner.TRACE = True (set only by tools/render.py, never during evaluation) every decision
is recorded in self.trace (per-step dicts) and self.trace_arrays (latents), which render.py writes next to the
video. Tracing only reads values the planner already computed; it does not change any decision.

Load in a worker with planner dict {"file": ".../scored.py", "cls": "ScoredPlanner", ...}.
"""
import time

import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent

LAST_AGENT = None  # the most recently reset agent in this process (read by tools/render.py after an episode)


class ScoredPlanner(GoalPlanningAgent):
    """GoalPlanningAgent whose candidate selection calls `self.score(pred)`.

    pred: (N, H, D) float32 imagined latents for N candidates over H = generate future blocks;
    pred[:, t] is the predicted latent after executing block t+1 of the candidate.
    Available state: self.goals (M, D) subgoal latents, self.index (active subgoal of the real agent),
    self.gap (M,) squared distance of each subgoal from the previous one, self.tau.
    score() returns (N,) costs; the lowest cost wins.
    """
    TRACE = False

    def __init__(self, policy_path, device="cuda", metric="l2", **kwargs):
        self.metric = metric  # set before super().__init__: the course base class calls reset() from __init__
        super().__init__(policy_path, device, **kwargs)
        # metric: "l2" = the course's squared L2 everywhere; "l1" = squared L1 norm, (sum |a-b|)^2, used in place of
        # squared L2 for the subgoal gaps, the tau switch rule and (in subclasses) all scoring/tracking distances.
        # Squaring keeps every ratio (tau, margins) on the same footing; L1 weighs many small deviations (e.g. a box)
        # relatively more than a few large ones (e.g. the hand). As in V-JEPA 2-AC's L1 planning energy.
        assert metric in ("l2", "l1"), metric
        self.metric = metric

    def sqdist(self, a, b):
        """Squared distance along the last dim under self.metric (broadcasts)."""
        d = a - b
        return d.square().sum(-1) if getattr(self, "metric", "l2") == "l2" else d.abs().sum(-1).square()

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        global LAST_AGENT
        super().reset(goal_frames, init_frame, seed)
        LAST_AGENT = self
        if getattr(self, "metric", "l2") != "l2" and self.goals is not None:  # gaps under the chosen metric
            prev = torch.cat([self._encode(np.asarray(init_frame)[None]), self.goals[:-1]])
            self.gap = self.sqdist(self.goals, prev)
        self.trace, self.trace_arrays = [], dict(z=[], cand_pred=[], cand_act=[])
        if self.TRACE and self.goals is not None:
            self.trace_arrays["goals"] = self.goals.float().cpu().numpy()
            self.trace_arrays["init"] = self._encode(np.asarray(init_frame)[None]).float().cpu().numpy()
            self.trace_arrays["gap"] = self.gap.float().cpu().numpy()

    def goal_index(self, z):
        if getattr(self, "metric", "l2") == "l2":
            return super().goal_index(z)  # the course rule, unchanged
        while self.index < len(self.goals) - 1 and \
                self.sqdist(z, self.goals[self.index]) < self.tau * self.gap[self.index]:
            self.index += 1
        return self.index

    @torch.no_grad()
    def score(self, pred):
        # Baseline rule: squared distance of the final predicted latent to the active subgoal.
        return self.sqdist(pred[:, -1], self.goals[self.index])

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError("Call agent.reset(goal_frames, init_frame) before step().")
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames + [z])[-ctx:]
        self.history = (self.history + [(z - self.z_mean) / self.z_std])[-self.policy.cfg.context:]
        index_before, jumps_before = self.index, len(getattr(self, "jumps", []))
        self.goal_index(z)  # advance the real agent's subgoal (same tau rule as the baseline)
        rec = None
        if self.TRACE:
            gap = self.gap.float().clamp(min=1e-6)
            d_all = self.sqdist(z.float(), self.goals.float()) / gap
            rec = dict(t=len(self.executed), index_before=index_before, index=self.index,
                       relocalized=len(getattr(self, "jumps", [])) > jumps_before,
                       d_all=[round(float(v), 3) for v in d_all])
            if hasattr(self, "streak"):  # R: subgoal it is considering and how many patience steps are met
                rec.update(r_candidate=self.candidate_goal, r_streak=self.streak)
            self.trace_arrays["z"].append(z.float().cpu().numpy())

        if not self.queue:
            t_plan = time.time()
            pctx = [self.history[0]] * (self.policy.cfg.context - len(self.history)) + self.history
            blocks = self._sample(torch.stack(pctx)[None], self.candidates)
            n = len(blocks)  # subclasses may add candidates (J: warm start)
            best = 0
            if n > 1:
                # Pair the C-1 earlier context frames with the blocks executed after them, then the candidates.
                past = self.executed[len(self.executed) - len(self.frames) + 1:] if len(self.frames) > 1 else []
                acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                with self._autocast():
                    pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                self.encoder.action_encoder(acts), self.generate)
                self.last_reached = self.last_parts = None
                self.cand_blocks = blocks  # (N, generate, A) normalized actions, for scores that use them (F)
                self.last_distance = self.score(pred.float())
                best = int(self.last_distance.argmin())
                self.chosen_plan, self.chosen_at_index = blocks[best], self.index
                if rec is not None:
                    self._trace_decision(rec, pred.float(), blocks, best)
            raw = np.clip(blocks[best, :self.execute].cpu().numpy() * self.a_std + self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
            if rec is not None:
                rec["action"] = [round(float(v), 3) for v in raw[0].reshape(-1)]
                rec["plan_ms"] = round(1000 * (time.time() - t_plan), 1)

        if rec is not None:
            self.trace.append(rec)
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1) - self.a_mean) / self.a_std).to(self.device))
        return block

    def _sample(self, z, n):
        """z (1, C, latent) policy context -> (n', generate, A) candidate action blocks. Same call as the course."""
        return self.policy.sample(z.expand(n, -1, -1), self.generate, self.n_steps, self.lag, self.generator)

    def _trace_decision(self, rec, pred, blocks, best):
        m = self.index
        gap_m = float(self.gap[m].float().clamp(min=1e-6))
        end = pred[:, -1]
        goal = self.goals[m].float()
        rec.update(
            cost=[round(float(v), 3) for v in self.last_distance],
            end_d=[round(float(v), 3) for v in self.sqdist(end, goal) / gap_m],  # baseline's metric
            best=best,
            # candidate diversity: mean pairwise squared distance of endpoints (in units of the active gap)
            # and mean std of the first action block across candidates (normalized action units)
            end_spread=round(float(torch.cdist(end, end).square().mean()) / gap_m, 3),
            act_spread=round(float(blocks[:, 0].float().std(0).mean()), 3),
        )
        if getattr(self, "last_reached", None) is not None:
            rec["reached"] = [int(v) for v in self.last_reached]
        for k, v in (getattr(self, "last_parts", None) or {}).items():  # score components set by score()
            rec[k] = [round(float(x), 3) for x in v] if torch.is_tensor(v) and v.ndim else round(float(v), 3)
        # Everything needed to re-score the same candidates offline with another rule:
        self.trace_arrays["cand_pred"].append(pred.cpu().numpy().astype(np.float16))      # (N, H, D)
        self.trace_arrays["cand_act"].append(blocks[:, 0].float().cpu().numpy().astype(np.float16))
