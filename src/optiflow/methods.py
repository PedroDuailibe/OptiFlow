"""Discrete methods. All iteration state belongs to the current run."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from ._arrays import Vector
from .dynamics import gradient_flow
from .integrators import Integrator
from .parametrizations import Identity
from .problem import Constraint, Point, Problem


class Method(ABC):
    @abstractmethod
    def step(self, problem: Problem, history: Sequence[Point], h: float) -> Vector:
        """Propose the next y without modifying any previous point."""

    def stopping_norm(self, problem: Problem, point: Point) -> float:
        return point.grad_norm


class GradientDescent(Method):
    def step(self, problem: Problem, history: Sequence[Point], h: float) -> Vector:
        p = history[-1]
        return p.y - h * p.gradient


class ProjectedGradient(Method):
    """A baseline that works directly on the original constrained problem."""

    def _constraint(self, problem: Problem) -> Constraint:
        if not isinstance(problem.parametrization, Identity) or problem.constraint is None:
            raise ValueError("projected gradient requires identity and a constraint")
        return problem.constraint

    def stopping_norm(self, problem: Problem, point: Point) -> float:
        self._constraint(problem)
        return point.residual

    def step(self, problem: Problem, history: Sequence[Point], h: float) -> Vector:
        p = history[-1]
        return self._constraint(problem).project(p.x - h * p.gradient)


@dataclass(frozen=True)
class _Momentum(Method):
    momentum: float = 0.9

    def __post_init__(self) -> None:
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in [0, 1)")

    def _extrapolate(self, history: Sequence[Point]) -> Vector:
        p = history[-1]
        previous = history[-2] if len(history) > 1 else p
        return p.y + self.momentum * (p.y - previous.y)


class HeavyBall(_Momentum):
    """Heavy ball with zero initial velocity."""

    def step(self, problem: Problem, history: Sequence[Point], h: float) -> Vector:
        return self._extrapolate(history) - h * history[-1].gradient


class Nesterov(_Momentum):
    """Constant momentum with the gradient evaluated at the look-ahead point."""

    def step(self, problem: Problem, history: Sequence[Point], h: float) -> Vector:
        lookahead = self._extrapolate(history)
        return lookahead - h * problem.gradient(lookahead)


@dataclass(frozen=True)
class FlowStep(Method):
    """Turn a fixed-step discretization of gradient flow into an optimizer."""

    integrator: Integrator

    def step(self, problem: Problem, history: Sequence[Point], h: float) -> Vector:
        t = (len(history) - 1) * h
        return self.integrator(gradient_flow(problem), t, history[-1].y, h)
