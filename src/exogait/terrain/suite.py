"""The fixed terrain test every controller takes (CPG, RL-only, hybrid): same courses, same order.

Test seeds start at 2 000 000 and the training curriculum only draws seeds below 1 000 000, so no test
course is ever trained on. The held-out families (waves, steps, mixed) never appear in training at all.
"""
from __future__ import annotations

from .courses import TRAIN_KINDS, UNSEEN_KINDS, Course, make_course

TEST_SEED0 = 2_000_000          # above every seed the training curriculum can draw
LEVELS = (0.5, 1.0)             # medium and hard


def test_courses(n: int = 10, kinds=None, levels=LEVELS) -> list[Course]:
    """n courses per family and level (flat has one level)."""
    out = []
    for kind in kinds or (*TRAIN_KINDS, *UNSEEN_KINDS):
        for d in ((0.0,) if kind == "flat" else levels):
            out += [make_course(kind, d, TEST_SEED0 + i) for i in range(n)]
    return out
