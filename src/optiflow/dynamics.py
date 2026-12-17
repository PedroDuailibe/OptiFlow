"""Continuous-time models, independent of the time-stepping scheme."""

from collections.abc import Callable

from ._arrays import Vector
from .problem import Problem

VectorField = Callable[[float, Vector], Vector]


def gradient_flow(problem: Problem) -> VectorField:
    """Return the Euclidean gradient field in parameter space, dy/dt = -∇(f ∘ φ)."""

    def field(t: float, y: Vector) -> Vector:
        return -problem.gradient(y)

    return field
