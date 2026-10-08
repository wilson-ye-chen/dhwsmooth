import numpy as np
from numpy.testing import assert_allclose

from dhwsmooth.maps import (
    apply_map,
    inverse_map,
    transport_map,
    wasserstein_loss,
)


def test_translation_map_inside_and_outside_grid():
    x_grid = np.linspace(-5.0, 5.0, 1001)
    shift = 1.25
    T = x_grid + shift
    x = np.array([-10.0, -4.2, 0.0, 3.7, 10.0])

    assert_allclose(
        apply_map(x_grid, T, x),
        x + shift,
        atol=1e-12,
    )
    assert_allclose(
        inverse_map(x_grid, T, x + shift),
        x,
        atol=1e-12,
    )


def test_transport_map_translation_completion():
    q_source = np.linspace(-2.0, 2.0, 101)
    shift = -0.7
    q_target = q_source + shift
    x_grid = np.linspace(-8.0, 8.0, 1601)

    T = transport_map(q_source, q_target, x_grid)

    assert_allclose(
        T,
        x_grid + shift,
        atol=1e-12,
    )


def test_nonlinear_map_inverse_and_monotonicity():
    x_grid = np.linspace(-10.0, 10.0, 4001)
    T = x_grid + 0.3 + 0.2 * np.tanh(x_grid / 1.5)

    assert np.all(np.diff(T) > 0)

    x = np.linspace(-15.0, 15.0, 501)
    y = apply_map(x_grid, T, x)
    x_back = inverse_map(x_grid, T, y)

    assert_allclose(x_back, x, atol=2e-10)


def test_wasserstein_loss_translation():
    q = np.linspace(-3.0, 3.0, 501)
    shift = 0.4

    assert_allclose(
        wasserstein_loss(q, q + shift),
        shift ** 2,
        atol=1e-14,
    )
