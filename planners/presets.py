"""Named planner presets: one short class name per configuration we evaluate.

evaluate.py names its report after the full config ({"agent": ..., every parameter}), which made filenames exceed
the 255-byte limit. With a preset the config is just {"agent": "planners.presets:DR", "candidates": 16,
"generate": 16, "execute": 1}; the planner parameters live here (and are written to params.json next to each run
by tools/eval.sh). Any key given in the config still overrides the preset (e.g. "candidates": 32).

    python planners/presets.py            # print every preset with its resolved parameters (JSON)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from displacement import DisplacementPlanner  # noqa: E402
from displacement_relocalize import DisplacementProgressRelocalizePlanner, DisplacementRelocalizePlanner  # noqa: E402
from lookahead import LookaheadPlanner  # noqa: E402
from coherence import F as _F, GF as _GF, K as _K  # noqa: E402
from compute import I as _I, J as _J  # noqa: E402
from hmm import G as _G  # noqa: E402
from offset_goal import E as _E, ER as _ER  # noqa: E402
from progress_relocalize import ProgressRelocalizePlanner  # noqa: E402
from relocalize import RelocalizePlanner  # noqa: E402
from scored import ScoredPlanner  # noqa: E402
from subgoal_progress import SubgoalProgressPlanner  # noqa: E402
from traj_cost import TrajCostPlanner  # noqa: E402

R_ = dict(back=2, ahead=3, margin=0.7, patience=4)       # R as first tested
R11 = dict(back=1, ahead=1, margin=0.7, patience=4)      # R limited to neighbouring subgoals

PRESETS = {
    # name: (base class, parameters); tau 0.25 unless stated
    "BASE":   (ScoredPlanner, dict(tau=0.25)),               # same behaviour as the course GoalPlanningAgent
    "A":      (TrajCostPlanner, dict(tau=0.25)),
    "B":      (LookaheadPlanner, dict(tau=0.25, beta=0.5)),
    "C":      (SubgoalProgressPlanner, dict(tau=0.25, hold=1)),
    "C2":     (SubgoalProgressPlanner, dict(tau=0.25, hold=2)),
    "R":      (RelocalizePlanner, dict(tau=0.25, **R_)),
    "CR":     (ProgressRelocalizePlanner, dict(tau=0.25, hold=2, **R_)),
    "CRb0":   (ProgressRelocalizePlanner, dict(tau=0.25, hold=2, **{**R_, "back": 0})),
    "D":      (DisplacementPlanner, dict(tau=0.25, alpha=0.5)),
    "D15":    (DisplacementPlanner, dict(tau=0.15, alpha=0.5)),
    "DR":     (DisplacementRelocalizePlanner, dict(tau=0.25, alpha=0.5, **R_)),
    "DR15":   (DisplacementRelocalizePlanner, dict(tau=0.15, alpha=0.5, **R_)),
    "DCR":    (DisplacementProgressRelocalizePlanner, dict(tau=0.25, alpha=0.5, hold=2, **R_)),
    "DR11":   (DisplacementRelocalizePlanner, dict(tau=0.25, alpha=0.5, **R11)),
    "DR11s":  (DisplacementRelocalizePlanner, dict(tau=0.25, alpha=0.5, skip_reached=True, **R11)),
    "DRd":    (DisplacementRelocalizePlanner, dict(tau=0.25, alpha=0.5, dwell=8, **R_)),
    "DR11sd": (DisplacementRelocalizePlanner, dict(tau=0.25, alpha=0.5, skip_reached=True, dwell=8, **R11)),
    "E":      (_E, dict(tau=0.25, beta=0.5)),
    "ER":     (_ER, dict(tau=0.25, beta=0.5, **R_)),
    # literature-inspired (see the docstrings): F = DR + BID backward coherence, G = D + HMM subgoal tracker,
    # H / HE = DR / E with squared-L1 instead of squared-L2 distances everywhere (V-JEPA 2-AC plans with L1)
    "F":      (_F, dict(tau=0.25, alpha=0.5, coh=0.5, coh_k=4, **R_)),
    "G":      (_G, dict(tau=0.25, alpha=0.5, temp=0.5, p_fwd=1 / 16, p_skip=0.005, p_back=0.01)),
    "H":      (DisplacementRelocalizePlanner, dict(tau=0.25, alpha=0.5, metric="l1", **R_)),
    "HE":     (_E, dict(tau=0.25, beta=0.5, metric="l1")),
    # compute: I = DR with 48 candidates for 8 decisions at the start and on each new furthest subgoal, else 16;
    # J = DR + warm start (previous plan, shifted, inpainted last block, as an extra candidate)
    # K = coherence only (baseline score and tau rule + F's coherence term): ablation of F without D and R
    "K":      (_K, dict(tau=0.25, coh=0.5, coh_k=4)),
    # GF = G + F's coherence term (HMM tracker instead of the tau rule and R)
    "GF":     (_GF, dict(tau=0.25, alpha=0.5, coh=0.5, coh_k=4, temp=0.5, p_fwd=1 / 16, p_skip=0.005, p_back=0.01)),
    "I":      (_I, dict(tau=0.25, alpha=0.5, hi=48, k=8, **R_)),
    "J":      (_J, dict(tau=0.25, alpha=0.5, **R_)),
}


def _make(name, base, params):
    def __init__(self, policy_path, device="cuda", **kwargs):
        base.__init__(self, policy_path, device, **{**params, **kwargs})
    return type(name, (base,), dict(__init__=__init__, PARAMS=params, __module__=__name__, __qualname__=name))


for _name, (_base, _params) in PRESETS.items():
    globals()[_name] = _make(_name, _base, _params)


def params(name):
    base, p = PRESETS[name]
    return dict(base=f"{base.__module__}.{base.__name__}", **p)


if __name__ == "__main__":
    print(json.dumps({n: params(n) for n in PRESETS}, indent=1))
