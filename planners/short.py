"""Short import paths for evaluate.py configs.

evaluate.py names each output JSON after the full config (agent path + every parameter); with long class paths the
name exceeded the 255-character filename limit and the finished run could not be saved. Same classes, short paths.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from displacement import DisplacementPlanner as D  # noqa: E402,F401
from displacement_relocalize import DisplacementProgressRelocalizePlanner as DCR  # noqa: E402,F401
from displacement_relocalize import DisplacementRelocalizePlanner as DR  # noqa: E402,F401
from offset_goal import E, ER  # noqa: E402,F401
