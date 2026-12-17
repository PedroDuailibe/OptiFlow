"""Single-step integrators and a separate adaptive reference calculation."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from ._arrays import Vector, vector
from .dynamics import VectorField

Integrator = Callable[[VectorField, float, Vector, float], Vector]


def euler(field: VectorField, t: float, y: Vector, h: float) -> Vector:
    return y + h * field(t, y)


def rk4(field: VectorField, t: float, y: Vector, h: float) -> Vector:
    """Classical fourth-order Runge–Kutta."""
    k1 = field(t, y)
    k2 = field(t + h / 2, y + h * k1 / 2)
    k3 = field(t + h / 2, y + h * k2 / 2)
    k4 = field(t + h, y + h * k3)
    return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def sample_flow(
    field: VectorField,
    y0: ArrayLike,
    times: ArrayLike,
    *,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> NDArray[np.float64]:
    """Approximate a flow with DOP853. Row i is y(times[i]), starting at times[0]."""
    t = vector(times, "times")
    if len(t) < 2 or not np.all(np.diff(t) > 0):
        raise ValueError("times must contain at least two strictly increasing samples")
    solution = solve_ivp(
        field,
        (t[0], t[-1]),
        vector(y0, "y0"),
        t_eval=t,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"reference integration failed: {solution.message}")
    return solution.y.T
