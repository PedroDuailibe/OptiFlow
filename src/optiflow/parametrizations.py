"""Coordinate maps and their vector-Jacobian products."""

from typing import Protocol

import numpy as np
from scipy.special import expit

from ._arrays import Vector


class Parametrization(Protocol):
    def forward(self, y: Vector) -> Vector:
        """Map parameters y to the original coordinates x."""
        ...

    def pullback(self, y: Vector, v: Vector) -> Vector:
        """Apply Dφ(y)ᵀ to v without constructing a dense Jacobian."""
        ...


class Identity:
    def forward(self, y: Vector) -> Vector:
        return y

    def pullback(self, y: Vector, v: Vector) -> Vector:
        return v


class Square:
    def forward(self, y: Vector) -> Vector:
        return y * y

    def pullback(self, y: Vector, v: Vector) -> Vector:
        return 2 * y * v


class Exponential:
    def forward(self, y: Vector) -> Vector:
        return np.exp(y)

    def pullback(self, y: Vector, v: Vector) -> Vector:
        return np.exp(y) * v


class Softplus:
    def forward(self, y: Vector) -> Vector:
        return np.logaddexp(0, y)

    def pullback(self, y: Vector, v: Vector) -> Vector:
        return expit(y) * v
