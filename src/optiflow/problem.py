"""Compose an objective, a coordinate map and the original feasible set."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import hypot, isfinite

import numpy as np
from numpy.typing import ArrayLike

from ._arrays import Vector, vector
from .objectives import Objective
from .parametrizations import Identity, Parametrization


class Constraint(ABC):
    """A closed convex set equipped with Euclidean projection."""

    @abstractmethod
    def project(self, x: Vector) -> Vector:
        """Return the nearest feasible point."""

    def residual(self, x: Vector, gradient: Vector) -> Vector:
        return x - vector(self.project(x - gradient), "projection", size=x.size)


class Nonnegative(Constraint):
    """The closed nonnegative orthant."""

    def project(self, x: Vector) -> Vector:
        return np.maximum(x, 0.0)

    def residual(self, x: Vector, gradient: Vector) -> Vector:
        # Equivalent to x - max(0, x - gradient), avoiding cancellation for large x.
        return np.minimum(x, gradient)


@dataclass(frozen=True)
class Point:
    """One accepted iterate, including both first-order diagnostics."""

    y: Vector
    x: Vector
    value: float
    gradient: Vector
    grad_norm: float
    residual: float


@dataclass(frozen=True)
class Problem:
    objective: Objective
    parametrization: Parametrization = field(default_factory=Identity)
    constraint: Constraint | None = None

    def _derivatives(self, y: Vector) -> tuple[Vector, Vector, Vector]:
        x = vector(self.parametrization.forward(y), "x")
        grad_x = vector(self.objective.gradient(x), "objective gradient", size=x.size)
        grad_y = vector(self.parametrization.pullback(y, grad_x), "pullback", size=y.size)
        return x, grad_x, grad_y

    def gradient(self, y: ArrayLike) -> Vector:
        """Gradient of the composite f ∘ φ, also used at internal ODE stages."""
        return self._derivatives(vector(y, "y"))[2]

    def evaluate(self, y: ArrayLike) -> Point:
        y = vector(y, "y").copy()
        x, grad_x, grad_y = self._derivatives(y)
        r = grad_x if self.constraint is None else self.constraint.residual(x, grad_x)

        value = float(self.objective.value(x))
        grad_norm = hypot(*grad_y)
        residual = hypot(*r)
        if not all(map(isfinite, (value, grad_norm, residual))):
            raise FloatingPointError("nonfinite objective or stationarity diagnostic")
        x, grad_y = x.copy(), grad_y.copy()
        for array in (y, x, grad_y):
            array.setflags(write=False)
        return Point(y, x, value, grad_y, grad_norm, residual)
