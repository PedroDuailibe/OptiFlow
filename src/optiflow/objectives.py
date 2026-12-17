"""Differentiable scalar functions in the original coordinates x."""

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from ._arrays import Vector, matrix, vector


class Objective(Protocol):
    def value(self, x: Vector) -> float: ...
    def gradient(self, x: Vector) -> Vector: ...


class Quadratic:
    """f(x) = (x - center)ᵀ A (x - center) / 2, for symmetric A."""

    def __init__(self, center: ArrayLike, hessian: ArrayLike | None = None):
        self.center = vector(center, "center").copy()
        if hessian is None:
            self.hessian = None  # Apply the identity in linear space.
            return
        n = self.center.size
        a = matrix(hessian)
        if a.shape != (n, n) or not np.allclose(a, a.T, rtol=1e-12, atol=1e-14):
            raise ValueError(f"hessian must be a symmetric {n}×{n} matrix")
        self.hessian = 0.5 * a + 0.5 * a.T

    def value(self, x: Vector) -> float:
        d = vector(x, "x", size=self.center.size) - self.center
        return float(0.5 * d @ self._apply(d))

    def gradient(self, x: Vector) -> Vector:
        return self._apply(vector(x, "x", size=self.center.size) - self.center)

    def _apply(self, d: Vector) -> Vector:
        return d if self.hessian is None else self.hessian @ d


class LeastSquares:
    """f(x) = ‖Ax - b‖² / 2, including rectangular and rank-deficient A."""

    def __init__(self, design: ArrayLike, target: ArrayLike):
        self.design = matrix(design)
        self.target = vector(target, "target", size=self.design.shape[0]).copy()

    def value(self, x: Vector) -> float:
        r = self.design @ x - self.target
        return float(0.5 * r @ r)

    def gradient(self, x: Vector) -> Vector:
        return self.design.T @ (self.design @ x - self.target)


class Rosenbrock:
    """The two-dimensional Rosenbrock function with minimum at (1, 1)."""

    def value(self, x: Vector) -> float:
        a, b = vector(x, "x", size=2)
        return float((1 - a) ** 2 + 100 * (b - a**2) ** 2)

    def gradient(self, x: Vector) -> Vector:
        a, b = vector(x, "x", size=2)
        return np.array([2 * (a - 1) - 400 * a * (b - a**2), 200 * (b - a**2)])
