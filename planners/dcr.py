"""Short import path for DCR (displacement + subgoal-progress + re-localization).

evaluate.py names its output file after the full config, and the long class path made that name exceed the
255-character filesystem limit. Same class as displacement_relocalize.DisplacementProgressRelocalizePlanner.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from displacement_relocalize import DisplacementProgressRelocalizePlanner as DCR  # noqa: E402,F401
