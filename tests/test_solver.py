import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from optiflow import (
    Exponential,
    FlowStep,
    GradientDescent,
    HeavyBall,
    LeastSquares,
    Nesterov,
    Nonnegative,
    Outcome,
    Problem,
    ProjectedGradient,
    Quadratic,
    Square,
    Stop,
    rk4,
    solve,
)

SQUARE = Problem(Quadratic([1]), Square(), Nonnegative())
DECAY = Problem(Quadratic([0]))


@pytest.mark.parametrize(
    "h, steps, x, outcome",
    [
        (0.1, 38, 1, Outcome.STATIONARY),
        (1 / 6, 1, 0, Outcome.FALSE_CONVERGENCE),
        (1 / 6 + 1e-10, 1, 1.44e-18, Outcome.FALSE_CONVERGENCE),
        (1 / 6 + 1e-6, 59, 1, Outcome.STATIONARY),
    ],
)
def test_square_example(h, steps, x, outcome):
    result = solve(SQUARE, GradientDescent(), [2], step_size=h)
    assert result.steps == steps
    assert result.stop == Stop.TOLERANCE
    assert result.outcome == outcome
    assert result.final.x[0] == pytest.approx(x, rel=1e-6, abs=0)
    assert result.final.grad_norm <= 1e-8
    assert result.final.residual == pytest.approx(abs(1 - x), abs=1e-8)


@given(magnitude=st.floats(1.01, 100.0), sign=st.sampled_from([-1, 1]))
def test_one_step_failure_curve(magnitude, sign):
    y0 = sign * magnitude
    h = 1 / (2 * (y0**2 - 1))
    r = solve(SQUARE, GradientDescent(), [y0], step_size=h)
    assert r.steps == 1
    assert r.outcome == Outcome.FALSE_CONVERGENCE
    assert r.final.residual == pytest.approx(1)


def test_same_step_different_discretization():
    result = solve(SQUARE, FlowStep(rk4), [2], step_size=1 / 6)
    assert result.steps == 1
    assert result.final.x[0] == 1
    assert result.outcome == Outcome.STATIONARY


def test_stationarity_tolerance_is_independent_of_stopping_tolerance():
    r = solve(DECAY, GradientDescent(), [0.01], step_size=1, tol=0.1, residual_tol=1e-6)
    assert r.outcome == Outcome.FALSE_CONVERGENCE
    assert r.steps == 0


def test_projected_gradient_at_a_constrained_minimum():
    problem = Problem(LeastSquares(np.eye(2), [-1, 3]), constraint=Nonnegative())
    r = solve(problem, ProjectedGradient(), [4, 4], step_size=1)
    assert r.steps == 1
    np.testing.assert_array_equal(r.final.x, [0, 3])
    assert r.final.grad_norm == 1
    assert r.final.residual == 0
    assert r.outcome == Outcome.STATIONARY


def test_projection_in_transformed_coordinates_is_rejected():
    with pytest.raises(ValueError, match="identity"):
        solve(SQUARE, ProjectedGradient(), [0], step_size=1)


@pytest.mark.parametrize("method, expected", [(HeavyBall(0.5), 0.0), (Nesterov(0.5), 0.25)])
def test_momentum_uses_expected_evaluation_point(method, expected):
    result = solve(DECAY, method, [2], step_size=0.5, max_steps=2)
    assert [p.y[0] for p in result.history] == [2, 1, expected]


def test_termination_at_initial_and_last_allowed_points():
    for y0, budget, outcome in [
        (0, 0, Outcome.STATIONARY),
        (1, 0, Outcome.UNRESOLVED),
        (1, 1, Outcome.STATIONARY),
    ]:
        r = solve(DECAY, GradientDescent(), [y0], step_size=1, max_steps=budget)
        assert r.steps == budget
        assert r.outcome == outcome


def test_cycle_damping_and_large_finite_growth_are_distinct():
    for h, outcome in [
        (2, Outcome.TWO_CYCLE),
        (1.99, Outcome.UNRESOLVED),
        (3, Outcome.DIVERGENCE_LIMIT),
    ]:
        r = solve(DECAY, GradientDescent(), [1], step_size=h, max_steps=10, divergence_limit=100)
        assert r.outcome == outcome


def test_overflow_keeps_only_finite_points():
    r = solve(SQUARE, GradientDescent(), [2], step_size=1e308)
    assert r.outcome == Outcome.NUMERICAL_FAILURE
    assert r.stop == Stop.NUMERICAL_ERROR
    assert r.error
    assert len(r.history) == 1
    assert r.final.y[0] == 2

    r = solve(Problem(Quadratic([1]), Exponential()), GradientDescent(), [1000], step_size=1)
    assert r.outcome == Outcome.NUMERICAL_FAILURE
    assert r.final is None


@pytest.mark.parametrize(
    "options",
    [
        {"step_size": 0},
        {"step_size": np.nan},
        {"tol": -1},
        {"max_steps": -1},
        {"divergence_limit": np.inf},
        {"residual_tol": -2},
    ],
)
def test_invalid_options_are_configuration_errors(options):
    with pytest.raises(ValueError):
        solve(DECAY, GradientDescent(), [1], **{"step_size": 1, **options})
