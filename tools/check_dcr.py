"""Toy check of DR/DCR scoring without loading models: python tools/check_dcr.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "planners"))
from displacement_relocalize import (DisplacementProgressRelocalizePlanner,  # noqa: E402
                                     DisplacementRelocalizePlanner)

goals = torch.tensor([[1., 0.], [2., 0.], [3., 0.]])
init = torch.tensor([[0., 0.]])
for cls in (DisplacementRelocalizePlanner, DisplacementProgressRelocalizePlanner):
    a = object.__new__(cls)
    a.goals, a.index, a.tau, a.alpha, a.hold = goals, 0, 0.25, 0.5, 2
    a.prev = torch.cat([init, goals[:-1]])
    a.gap = (goals - a.prev).square().sum(-1)
    a.frames = [torch.tensor([0., 1.])]          # real scene: offset +1 in y vs the demo
    line = lambda xs, y=1.: torch.tensor([[x, y] for x in xs])
    pred = torch.stack([
        line([0.2, 0.4, 0.6, 0.8, 1.0, 1.0]),     # moves like the demo, keeps the offset
        line([0., 0., 0., 0., 0., 0.]),           # stays
        line([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 0.), # removes the offset, moves only part-way
    ])
    cost = a.score(pred)
    print(cls.__name__, [round(c, 2) for c in cost.tolist()], "best", int(cost.argmin()))
    assert int(cost.argmin()) == 0
print("check passed")
