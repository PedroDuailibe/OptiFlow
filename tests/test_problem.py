import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from optiflow import (
    Exponential,
    Identity,
    LeastSquares,
    Nonnegative,
    Problem,
    Quadratic,
    Rosenbrock,
    Softplus,
    Square,
)


@pytest.mark.parametrize("phi", [Identity(), Square(), Exponential(), Softplus()])
@pytest.mark.parametrize(
    "objective",
    [
        Quadratic([1, 2], [[2, -1], [-1, 1]]),
        LeastSquares([[2, -1], [0, 2], [3, 4]], [3, 1, -5]),
        Rosenbrock(),
    ],
)
def test_pullback_matches_centered_difference(objective, phi):
    problem = Problem(objective, phi)
    y = np.array([0.7, -1.2])
    eps = 1e-6
    expected = [
        (objective.value(phi.forward(y + d)) - objective.value(phi.forward(y - d))) / (2 * eps)
        for d in eps * np.eye(2)
    ]
    np.testing.assert_allclose(problem.gradient(y), expected, rtol=2e-7, atol=1e-8)


def test_custom_map_can_change_dimension():
    class Line:
        def forward(self, y):
            return np.array([y[0], 2 * y[0]])

        def pullback(self, y, v):
            return np.array([v[0] + 2 * v[1]])

    p = Problem(Quadratic([0, 0]), Line()).evaluate([3])
    np.testing.assert_array_equal(p.x, [3, 6])
    np.testing.assert_array_equal(p.gradient, [15])
    assert p.residual == pytest.approx(np.sqrt(45))


@given(st.floats(-1e3, 1e3, allow_subnormal=False))
def test_square_stationarity_is_sign_symmetric(y):
    problem = Problem(Quadratic([3]), Square(), Nonnegative())
    a, b = problem.evaluate([y]), problem.evaluate([-y])
    assert a.value == b.value
    assert a.residual == b.residual
    np.testing.assert_array_equal(a.gradient, -b.gradient)


def test_softplus_is_stable_at_extreme_inputs():
    y = np.array([-1000.0, 1000.0])
    with np.errstate(over="raise"):
        np.testing.assert_allclose(Softplus().forward(y), [0, 1000])
        np.testing.assert_allclose(Softplus().pullback(y, np.ones(2)), [0, 1])


def test_projected_residual_at_the_boundary_depends_on_gradient_direction():
    for center, expected in [([-1], 0), ([1], 1)]:
        p = Problem(Quadratic(center), Square(), Nonnegative()).evaluate([0])
        assert p.grad_norm == 0
        assert p.residual == expected


def test_shapes_cannot_broadcast_silently():
    with pytest.raises(ValueError, match="symmetric"):
        Quadratic([1, 0], [[1, 1], [0, 1]])
    with pytest.raises(ValueError, match="length"):
        Problem(Quadratic([1, 1])).evaluate([2])
    with pytest.raises(ValueError, match="vector"):
        Problem(Quadratic([1, 1])).evaluate([[2], [2]])


def test_nonnegative_residual_preserves_small_gradients_at_large_x():
    r = Nonnegative().residual(np.array([1e7]), np.array([1e-12]))
    assert r[0] == 1e-12


def test_recorded_iterates_are_snapshots():
    start = np.array([2.0])
    p = Problem(Quadratic([1]), Square()).evaluate(start)
    start[0] = -1
    assert p.y[0] == 2
    for a in (p.y, p.x, p.gradient):
        assert not a.flags.writeable
