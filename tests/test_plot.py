import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from dhwsmooth.plot import (
    kde_to_density,
    plot_density_path,
    plot_map_history,
    plot_seasonal_cycle,
    plot_seasonal_history,
    quantile_to_density,
)


def _history_fixture():
    x_grid = np.linspace(-5.0, 5.0, 501)
    m = 4
    times = 5

    trend = np.array([
        x_grid + 0.05 * t + 0.03 * np.tanh(x_grid)
        for t in range(times)
    ])

    a = np.array([-0.20, 0.05, 0.18, -0.03])
    r = np.array([0.08, -0.02, -0.06, 0.00])

    seasonal = np.empty((times, m, len(x_grid)))
    for t in range(times):
        for j in range(m):
            seasonal[t, j] = (
                x_grid
                + a[j]
                + (1 + 0.05 * t) * r[j] * np.tanh(x_grid)
            )

    history = {
        'trend': trend,
        'seasonal': seasonal,
    }

    return x_grid, history


def test_quantile_to_density_integrates_to_one():
    p_grid = np.linspace(0.001, 0.999, 999)
    q = norm.ppf(p_grid)

    x, f = quantile_to_density(q, p_grid)
    area = np.trapezoid(f, x)

    assert np.all(np.isfinite(f))
    assert np.all(f > 0)
    assert 0.99 < area < 1.01


def test_kde_to_density_integrates_to_one():
    rng = np.random.default_rng(1234)
    x, f = kde_to_density(rng.normal(size=2000))
    area = np.trapezoid(f, x)

    assert np.all(np.isfinite(f))
    assert np.all(f >= 0)
    assert 0.98 < area < 1.02


def test_density_path_accepts_existing_axis():
    p_grid = np.linspace(0.01, 0.99, 99)
    q = norm.ppf(p_grid)
    path = np.array([
        q + 0.1 * t
        for t in range(6)
    ])

    fig, ax = plt.subplots()
    returned_fig, returned_ax = plot_density_path(
        path,
        p_grid=p_grid,
        density_method='quantile',
        ax=ax,
    )

    assert returned_fig is fig
    assert returned_ax is ax
    assert len(ax.collections) == len(path)
    plt.close(fig)


def test_map_history_and_seasonal_cycle_plot():
    x_grid, history = _history_fixture()

    fig1, ax1 = plot_map_history(
        history,
        x_grid,
        component='trend',
        times=[0, 2, 4],
    )
    assert len(ax1.lines) >= 4
    plt.close(fig1)

    fig2, ax2 = plot_seasonal_cycle(
        history,
        x_grid,
        time=-1,
    )
    assert len(ax2.lines) >= 5
    plt.close(fig2)


def test_seasonal_history_uses_colour_for_season_and_style_for_time():
    x_grid, history = _history_fixture()
    m = history['seasonal'].shape[1]
    times = [0, 2, 4]

    fig, ax = plot_seasonal_history(
        history,
        x_grid,
        times=times,
    )

    data_lines = ax.lines[:m * len(times)]

    for j in range(m):
        lines = data_lines[
            j * len(times):(j + 1) * len(times)
        ]
        assert len({line.get_color() for line in lines}) == 1
        assert len({line.get_linestyle() for line in lines}) == len(times)

    plt.close(fig)
