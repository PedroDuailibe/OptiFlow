import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from optiflow import (
    FlowStep,
    GradientDescent,
    Nonnegative,
    Problem,
    Quadratic,
    Square,
    euler,
    gradient_flow,
    rk4,
    sample_flow,
    solve,
)


@given(st.floats(-2, 2), st.floats(0.001, 0.1))
def test_euler_and_gradient_descent_agree(y, h):
    problem = Problem(Quadratic([1]), Square())
    gd = solve(problem, GradientDescent(), [y], step_size=h, max_steps=10)
    ode = solve(problem, FlowStep(euler), [y], step_size=h, max_steps=10)
    assert gd.outcome == ode.outcome
    for a, b in zip(gd.history, ode.history, strict=True):
        np.testing.assert_array_equal(a.y, b.y)


@pytest.mark.parametrize("step, order", [(euler, 1), (rk4, 4)])
def test_global_error_order_for_exponential_decay(step, order):
    def error(n):
        y = np.array([1.0])
        for k in range(n):
            y = step(lambda t, y: -y, k / n, y, 1 / n)
        return abs(y[0] - math.exp(-1))

    assert error(32) / error(64) == pytest.approx(2**order, rel=0.03)


def test_rk4_uses_stage_times_for_nonautonomous_equations():
    np.testing.assert_allclose(rk4(lambda t, y: np.array([t**3]), 1.0, np.zeros(1), 1), [15 / 4])


def test_square_flow_agrees_with_exact_solution():
    problem = Problem(Quadratic([1]), Square(), Nonnegative())
    t = np.linspace(0, 2, 100)
    samples = sample_flow(gradient_flow(problem), [2], t)
    assert samples.shape == (len(t), 1)
    exact = 1 / (1 - 0.75 * np.exp(-4 * t))
    np.testing.assert_allclose(samples[:, 0] ** 2, exact, rtol=1e-9)


def test_reference_requires_increasing_times():
    with pytest.raises(ValueError, match="increasing"):
        sample_flow(lambda t, y: -y, [1], [0, 1, 1])
