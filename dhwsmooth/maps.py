import numpy as np


def _interp_map(x, y, z):
    """
    Evaluate a strictly increasing map specified by knot pairs (x, y).

    Between knots, the map is piecewise linear. Outside the knot range,
    the boundary displacement y - x is continued with unit slope.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError('Map knots must be one-dimensional.')

    if x.shape != y.shape:
        raise ValueError('Map input and output knots must have the same shape.')

    if len(x) < 2:
        raise ValueError('At least two map knots are required.')

    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError('Map knots must be finite.')

    if np.any(np.diff(x) <= 0):
        raise ValueError('Map input knots must be strictly increasing.')

    if np.any(np.diff(y) <= 0):
        raise ValueError('Map output knots must be strictly increasing.')

    displacement = y - x

    return z + np.interp(
        z,
        x,
        displacement,
        left=displacement[0],
        right=displacement[-1],
    )


def apply_map(x_grid, T, x):
    """Evaluate a map T represented by T(x_grid)."""
    return _interp_map(x_grid, T, x)


def inverse_map(x_grid, T, y):
    """Evaluate the inverse of a map T represented by T(x_grid)."""
    return _interp_map(T, x_grid, y)


def transport_map(q_source, q_target, x_grid):
    """
    Construct the monotone transport map from source to target quantiles.

    q_source and q_target must be evaluated on the same probability grid.
    The map is returned on x_grid.
    """
    return _interp_map(q_source, q_target, x_grid)


def wasserstein_loss(q1, q2):
    """Squared 2-Wasserstein distance on an equally spaced probability grid."""
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)

    if q1.shape != q2.shape:
        raise ValueError('Quantile functions must have the same shape.')

    if np.any(~np.isfinite(q1)) or np.any(~np.isfinite(q2)):
        raise ValueError('Quantile functions must be finite.')

    return np.mean((q1 - q2) ** 2)
