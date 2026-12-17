"""A shared trajectory recorder and stopping policy for all discrete methods."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike

from ._arrays import vector
from .diagnostics import Outcome, Stop, classify
from .methods import Method
from .problem import Point, Problem


@dataclass(frozen=True)
class Result:
    history: tuple[Point, ...]
    step_size: float
    stop: Stop
    outcome: Outcome
    error: str | None = None

    @property
    def steps(self) -> int:
        """Number of completed updates. The initial point has index zero."""
        return max(0, len(self.history) - 1)

    @property
    def final(self) -> Point | None:
        """Last finite point, or None if even the initial evaluation failed."""
        return self.history[-1] if self.history else None


def solve(
    problem: Problem,
    method: Method,
    y0: ArrayLike,
    *,
    step_size: float,
    max_steps: int = 1000,
    tol: float = 1e-8,
    residual_tol: float | None = None,
    divergence_limit: float = 1e8,
) -> Result:
    """Run from parameter coordinates y0, retaining every finite iterate.

    tol controls the method's stopping test. residual_tol defaults to tol and
    independently checks first-order stationarity in the original problem.
    """
    if residual_tol is None:
        residual_tol = tol
    if not isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    if not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if not all(isfinite(v) and v >= 0 for v in (tol, residual_tol)):
        raise ValueError("tolerances must be finite and nonnegative")
    if not isfinite(divergence_limit) or divergence_limit <= 0:
        raise ValueError("divergence_limit must be finite and positive")

    y = vector(y0, "y0")
    history: list[Point] = []
    error = None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for k in range(max_steps + 1):
                p = problem.evaluate(y)
                history.append(p)
                if max(np.max(np.abs(p.y)), np.max(np.abs(p.x))) >= divergence_limit:
                    stop = Stop.MAGNITUDE_LIMIT
                    break
                if method.stopping_norm(problem, p) <= tol:
                    stop = Stop.TOLERANCE
                    break
                if k == max_steps:
                    stop = Stop.STEP_LIMIT
                    break
                y = vector(method.step(problem, history, step_size), "next y", size=y.size)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        stop = Stop.NUMERICAL_ERROR
        error = str(exc)

    return Result(tuple(history), step_size, stop, classify(history, stop, residual_tol), error)
