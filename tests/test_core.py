import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import norm

from dhwsmooth.core import DistHoltWinters, DistHoltWintersSampler


ATOL = 5e-8


def _hw_step(alpha, beta, gamma, y, state, m):
    level, trend, seasonal, phase = state
    forecast = level + trend + seasonal[phase]
    level_new = (
        (1 - alpha) * (level + trend)
        + alpha * (y - seasonal[phase])
    )
    trend_new = (
        (1 - beta) * trend
        + beta * (level_new - level)
    )
    seasonal_new = seasonal.copy()
    seasonal_new[phase] = (
        (1 - gamma) * seasonal[phase]
        + gamma * (y - level - trend)
    )
    return forecast, (
        level_new,
        trend_new,
        seasonal_new,
        (phase + 1) % m,
    )


def _hw_filter(alpha, beta, gamma, y, state, m):
    forecasts = np.empty(len(y))
    for t in range(len(y)):
        forecasts[t], state = _hw_step(
            alpha, beta, gamma, y[t], state, m
        )
    return forecasts, state


def _hw_forecast(state, h, m):
    level, trend, seasonal, phase = state
    return np.array([
        level + (r + 1) * trend + seasonal[(phase + r) % m]
        for r in range(h)
    ])


def _translation_setup():
    m = 4
    p_grid = np.linspace(0.001, 0.999, 199)
    q0 = norm.ppf(p_grid)
    x_grid = np.linspace(-20.0, 20.0, 4001)

    alpha = 0.35
    beta = 0.25
    gamma = 0.40

    level0 = 0.40
    trend0 = 0.15
    season0 = np.array([-0.20, 0.10, 0.30, -0.20])

    scalar_state = (
        level0,
        trend0,
        season0.copy(),
        0,
    )
    dhw_state = (
        q0 + level0,
        x_grid + trend0,
        np.array([x_grid + s for s in season0]),
        0,
    )

    return (
        m,
        q0,
        x_grid,
        alpha,
        beta,
        gamma,
        scalar_state,
        dhw_state,
    )


def test_step_reduces_to_additive_holt_winters():
    (
        m, q0, x_grid, alpha, beta, gamma,
        scalar_state, dhw_state,
    ) = _translation_setup()

    model = DistHoltWinters(m=m, x_grid=x_grid)
    y = 0.55

    scalar_mu, scalar_new = _hw_step(
        alpha, beta, gamma, y, scalar_state, m
    )
    dhw_mu, dhw_new = model.step(
        alpha, beta, gamma, q0 + y, dhw_state
    )

    assert_allclose(dhw_mu, q0 + scalar_mu, atol=ATOL)
    assert_allclose(dhw_new[0], q0 + scalar_new[0], atol=ATOL)
    assert_allclose(dhw_new[1], x_grid + scalar_new[1], atol=ATOL)
    assert_allclose(
        dhw_new[2],
        np.array([x_grid + s for s in scalar_new[2]]),
        atol=ATOL,
    )
    assert dhw_new[3] == scalar_new[3]


def test_filter_forecast_and_history_reduce_to_additive_holt_winters():
    (
        m, q0, x_grid, alpha, beta, gamma,
        scalar_state, dhw_state,
    ) = _translation_setup()

    model = DistHoltWinters(m=m, x_grid=x_grid)

    n = 32
    t = np.arange(n)
    season0 = scalar_state[2]
    y = (
        0.40
        + 0.08 * t
        + season0[t % m]
        + 0.05 * np.cos(0.70 * t)
    )
    q_obs = np.array([q0 + yt for yt in y])

    scalar_mu, scalar_final = _hw_filter(
        alpha, beta, gamma, y, scalar_state, m
    )
    dhw_mu, dhw_final, history = model.filter(
        alpha,
        beta,
        gamma,
        q_obs,
        dhw_state,
        return_state=True,
        return_history=True,
    )

    assert_allclose(
        dhw_mu,
        q0[None, :] + scalar_mu[:, None],
        atol=ATOL,
    )

    h = 8
    scalar_fcst = _hw_forecast(scalar_final, h, m)
    dhw_fcst = model.forecast(dhw_final, h)

    assert_allclose(
        dhw_fcst,
        q0[None, :] + scalar_fcst[:, None],
        atol=ATOL,
    )

    assert history['level'].shape == (n + 1, len(q0))
    assert history['trend'].shape == (n + 1, len(x_grid))
    assert history['seasonal'].shape == (n + 1, m, len(x_grid))
    assert history['phase'].shape == (n + 1,)

    assert_allclose(history['level'][0], dhw_state[0])
    assert_allclose(history['level'][-1], dhw_final[0])
    assert history['phase'][0] == dhw_state[3]
    assert history['phase'][-1] == dhw_final[3]


def test_initialise_respects_phase_alignment():
    m = 4
    p = np.linspace(0.001, 0.999, 99)
    q0 = norm.ppf(p)
    x_grid = np.linspace(-10.0, 10.0, 2001)
    model = DistHoltWinters(m=m, x_grid=x_grid)

    phase = 2
    seasonal = np.array([-0.30, 0.10, 0.25, -0.05])

    rows = []
    for _ in range(3):
        for j in range(m):
            position = (phase + j) % m
            rows.append(q0 + 0.5 + seasonal[position])

    state = model.initialise(
        np.array(rows),
        phase=phase,
    )

    assert state[3] == phase
    assert_allclose(state[0], q0 + 0.5, atol=ATOL)

    for j in range(m):
        assert_allclose(
            state[2][j],
            x_grid + seasonal[j],
            atol=ATOL,
        )


def test_sampler_reproducibility_and_history_consistency():
    (
        m, q0, x_grid, alpha, beta, gamma,
        _, dhw_state,
    ) = _translation_setup()

    def err_map(q_mu, rng):
        return q_mu + rng.normal(0.0, 0.03)

    sampler = DistHoltWintersSampler(
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        m=m,
        x_grid=x_grid,
        err_map=err_map,
        init=dhw_state,
    )

    y1, mu1, history1 = sampler.sample_path(
        12,
        rng=np.random.default_rng(1234),
        return_history=True,
    )
    y2, mu2, history2 = sampler.sample_path(
        12,
        rng=np.random.default_rng(1234),
        return_history=True,
    )

    assert_allclose(y1, y2, atol=0)
    assert_allclose(mu1, mu2, atol=0)

    for key in history1:
        assert_allclose(history1[key], history2[key], atol=0)

    for t in range(12):
        state_t = (
            history1['level'][t],
            history1['trend'][t],
            history1['seasonal'][t],
            int(history1['phase'][t]),
        )
        assert_allclose(
            mu1[t],
            sampler.model.forecast(state_t, 1)[0],
            atol=ATOL,
        )
