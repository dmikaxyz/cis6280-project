# Results

Every number in the report comes from a JSON report written by the course's `evaluate.py`.

- `dev/<YYYYmmdd-HHMMSS>_<presets>/`: development runs (`bash tools/eval.sh dev <PRESETS>`), the first 24 of the
  300 validation scenes. Each folder holds the evaluate.py reports, renamed to `<preset>.s<sample seed>.json`
  (contents unchanged), `params.json` (every planner parameter and the git commit) and `run.log`.
- `dev/legacy/`: development runs from before the timestamped folders (same format, moved by
  `tools/tidy_results.py --legacy`).
- `official/`: the 300-scene runs with sample seeds 0, 2 and 3 (`bash tools/eval.sh official <PRESET>`).
- `logs/`: queue and run logs (appended, never overwritten).
- `smoke/`, `videos/`: short test episodes and traced episodes from `tools/render.py`; their `*.trace.json` files
  are in git.

Tables: `python tools/summarize.py results/dev` (or a single run folder).

The episode videos (`*.mp4`) and the per-decision trace arrays (`*.trace.npz`, imagined latents of every
candidate) are too large for git (about 280 MB). They are attached to the GitHub release as
`videos-and-traces.zip`; unzip it in the repository root to restore them in place.
