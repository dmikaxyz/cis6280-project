Here is how the final project will be graded. This post also covers the items the planning README said would be announced separately.

Evaluation. There is no held-out test set. You run the official evaluate.py yourself and report the numbers. Use the 300 validation scenes with seeds 0, 2 and 3: the Stage 5 commands in the training README, with --scenes 300 --sample-seeds 0 2 3. You may change how evaluate.py builds your agent. Do not change the scenes, seeds, horizon, target count or metric. We will not rerun submissions. We will read the code of the top three teams on each track and of any team whose numbers don't add up. Using a world model is recommended but not required.

Submission. Submit a PDF report and a link to your code by December 14.

Rubric (100 points)

Problem and hypothesis (10)

Method (20): Precise enough to reimplement. Report any privileged state, scripted controllers or extra data you used.

Official results (10): All 300 scenes with seeds 0, 2 and 3, next to both baselines (1.27 and 1.41). Include your config and compute ratio.

Experiment A (10):

Planning: ablate each change to the planner.

Training: compare with and without world-model ranking of candidates. If you don't use a world model, rank your candidates with the provided one.

Experiment B (10):

Planning: a score vs. compute curve.

Training: evidence for each stage you changed.

Analysis (10): Failure cases and what didn't work.

Writing (10): Clear figures, a code link and the command behind each number. Also an AI-use statement: which AI tools you used, for which parts, and how.

Performance (20): See below.

A Planning team that changes the frozen world model, policy or goals.npz is graded as a Training team.

Performance. Points = 10 + 10 × Δ / F, clipped to 0–20 and rounded. Δ is your Mean boxes minus 1.41. F is 0.3 for Planning and 1.0 for Training. A config counts only if its mean agent_s per episode is at most 3× the baseline planner's on the same GPU. You can find agent_s in the JSON that evaluate.py writes. On each track, the top three teams by Mean boxes within this limit get a bonus of +10, +6 and +3. To be eligible for the bonus, include the JSON files that evaluate.py wrote for your reported runs with your code.

Integrity. We trust your numbers. A disclosed issue costs only the points it affects. A hidden one costs all credit for the results that depend on it. Test-time shortcuts earn no Performance or bonus points, even if disclosed. Examples are a simulator inside the agent, reading simulator state, rebuilding the scene from the episode seed, and hard-coding by scene.