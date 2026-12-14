"""Variant CR: subgoal-progress scoring (C, with `hold`) + subgoal re-localization (R).

C changes how imagined candidates are ranked; R changes which subgoal the real agent is chasing. They act on
different parts of the planner, so they combine by multiple inheritance: score() from SubgoalProgressPlanner,
goal_index()/reset() from RelocalizePlanner.

evaluate.py config: {"agent": "planners.progress_relocalize:ProgressRelocalizePlanner", "candidates": 16,
    "generate": 16, "execute": 1, "tau": 0.25, "hold": 2, "back": 2, "ahead": 3, "margin": 0.7, "patience": 4}
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relocalize import RelocalizePlanner  # noqa: E402
from subgoal_progress import SubgoalProgressPlanner  # noqa: E402


class ProgressRelocalizePlanner(RelocalizePlanner, SubgoalProgressPlanner):
    """MRO: RelocalizePlanner -> SubgoalProgressPlanner -> ScoredPlanner -> GoalPlanningAgent."""
