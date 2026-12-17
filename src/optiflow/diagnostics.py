"""Interpret finite-run evidence separately from the solver's stopping rule."""

from collections.abc import Sequence
from enum import StrEnum

import numpy as np

from .problem import Point


class Stop(StrEnum):
    TOLERANCE = "tolerance"
    STEP_LIMIT = "step_limit"
    MAGNITUDE_LIMIT = "magnitude_limit"
    NUMERICAL_ERROR = "numerical_error"


class Outcome(StrEnum):
    STATIONARY = "stationary"
    FALSE_CONVERGENCE = "false_convergence"
    TWO_CYCLE = "two_cycle"
    UNRESOLVED = "unresolved"
    DIVERGENCE_LIMIT = "divergence_limit"
    NUMERICAL_FAILURE = "numerical_failure"


def classify(history: Sequence[Point], stop: Stop, residual_tol: float) -> Outcome:
    if stop == Stop.NUMERICAL_ERROR:
        return Outcome.NUMERICAL_FAILURE
    if stop == Stop.MAGNITUDE_LIMIT:
        return Outcome.DIVERGENCE_LIMIT
    if stop == Stop.TOLERANCE:
        if history[-1].residual <= residual_tol:
            return Outcome.STATIONARY
        return Outcome.FALSE_CONVERGENCE

    # Require three exact repeats of two different states at the budget boundary.
    # Damped oscillations alone are insufficient evidence of a cycle.
    tail = history[-6:]
    if (
        len(tail) == 6
        and not np.array_equal(tail[0].y, tail[1].y)
        and all(np.array_equal(a.y, b.y) for a, b in zip(tail, tail[2:], strict=False))
    ):
        return Outcome.TWO_CYCLE
    return Outcome.UNRESOLVED
