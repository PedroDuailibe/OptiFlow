"""Translate a TOML experiment into the same objects used by the Python API."""

from collections.abc import Iterator
from typing import Any

from .experiments import Trial, sweep
from .integrators import euler, rk4
from .methods import FlowStep, GradientDescent, HeavyBall, Nesterov, ProjectedGradient
from .objectives import LeastSquares, Quadratic, Rosenbrock
from .parametrizations import Exponential, Identity, Softplus, Square
from .problem import Nonnegative

_OBJECTIVES = {"quadratic": Quadratic, "least_squares": LeastSquares, "rosenbrock": Rosenbrock}
_MAPS = {"identity": Identity, "square": Square, "exp": Exponential, "softplus": Softplus}
_CONSTRAINTS = {"unconstrained": None, "nonnegative": Nonnegative()}


def _select(registry: dict, name: str):
    if name not in registry:
        raise ValueError(f"unknown name {name!r}, expected one of {', '.join(registry)}")
    return registry[name]


def _objective(name: str, **kwargs):
    return _select(_OBJECTIVES, name)(**kwargs)


def _grid(
    parametrizations: list[str],
    methods: list[str],
    initial_points: list[list[float]],
    step_sizes: list[float],
    momentum: float = 0.9,
) -> dict:
    registry = {
        "gd": GradientDescent(),
        "heavy_ball": HeavyBall(momentum),
        "nesterov": Nesterov(momentum),
        "projected": ProjectedGradient(),
        "euler": FlowStep(euler),
        "rk4": FlowStep(rk4),
    }
    return {
        "parametrizations": {name: _select(_MAPS, name)() for name in parametrizations},
        "methods": {name: _select(registry, name) for name in methods},
        "initial_points": initial_points,
        "step_sizes": step_sizes,
    }


def run_config(
    *,
    objective: dict[str, Any],
    grid: dict[str, Any],
    constraint: str = "unconstrained",
    solver: dict[str, Any] | None = None,
) -> Iterator[Trial]:
    """Run the contents of a parsed TOML document using only named built-ins."""
    return sweep(
        _objective(**objective),
        constraint=_select(_CONSTRAINTS, constraint),
        **_grid(**grid),
        **(solver or {}),
    )
