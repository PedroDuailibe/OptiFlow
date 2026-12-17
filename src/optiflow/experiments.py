"""Deterministic parameter sweeps. No configuration files required."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import TypedDict, Unpack

from numpy.typing import ArrayLike

from ._arrays import vector
from .methods import Method
from .objectives import Objective
from .parametrizations import Parametrization
from .problem import Constraint, Problem
from .solver import Result, solve


class SolverOptions(TypedDict, total=False):
    max_steps: int
    tol: float
    residual_tol: float
    divergence_limit: float


@dataclass(frozen=True)
class Trial:
    parametrization: str
    method: str
    y0: tuple[float, ...]
    result: Result


def sweep(
    objective: Objective,
    *,
    parametrizations: Mapping[str, Parametrization],
    methods: Mapping[str, Method],
    initial_points: Sequence[ArrayLike],
    step_sizes: Sequence[float],
    constraint: Constraint | None = None,
    **options: Unpack[SolverOptions],
) -> Iterator[Trial]:
    """Yield one independent trial per Cartesian product entry, in input order."""
    if not parametrizations or not methods or not len(initial_points) or not len(step_sizes):
        raise ValueError("every sweep axis must have at least one entry")
    for (name, phi), (label, method), y0, h in product(
        parametrizations.items(), methods.items(), initial_points, step_sizes
    ):
        initial = tuple(vector(y0, "initial point").tolist())
        result = solve(Problem(objective, phi, constraint), method, initial, step_size=h, **options)
        yield Trial(name, label, initial, result)
