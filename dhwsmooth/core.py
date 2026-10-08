import numpy as np
from scipy.optimize import minimize

from .maps import apply_map, inverse_map, transport_map


class DistHoltWinters:
    def __init__(self, m, x_grid):
        if not isinstance(m, (int, np.integer)) or m < 1:
            raise ValueError('m must be a positive integer.')

        x_grid = np.asarray(x_grid, dtype=float)

        if x_grid.ndim != 1 or len(x_grid) < 2:
            raise ValueError('x_grid must be one-dimensional with at least two points.')

        if np.any(~np.isfinite(x_grid)):
            raise ValueError('x_grid must be finite.')

        if np.any(np.diff(x_grid) <= 0):
            raise ValueError('x_grid must be strictly increasing.')

        self.m = int(m)
        self.x_grid = x_grid

        self.alpha = None
        self.beta = None
        self.gamma = None

    def _validate_params(self, alpha, beta, gamma):
        params = np.asarray([alpha, beta, gamma], dtype=float)

        if np.any(~np.isfinite(params)):
            raise ValueError('Smoothing parameters must be finite.')

        if np.any((params < 0) | (params > 1)):
            raise ValueError('Smoothing parameters must lie in [0, 1].')

    def _validate_quantiles(self, q, name='Quantile function'):
        q = np.asarray(q, dtype=float)

        if q.ndim != 1 or len(q) < 2:
            raise ValueError(f'{name} must be one-dimensional with at least two points.')

        if np.any(~np.isfinite(q)):
            raise ValueError(f'{name} must be finite.')

        if np.any(np.diff(q) <= 0):
            raise ValueError(f'{name} must be strictly increasing.')

        return q

    def _validate_series(self, y):
        y = np.asarray(y, dtype=float)

        if y.ndim != 2 or y.shape[1] < 2:
            raise ValueError('y must be a two-dimensional array of quantile functions.')

        if np.any(~np.isfinite(y)):
            raise ValueError('y must be finite.')

        if np.any(np.diff(y, axis=1) <= 0):
            raise ValueError('Each quantile function in y must be strictly increasing.')

        return y

    def _validate_state(self, state):
        if not isinstance(state, (tuple, list)) or len(state) != 4:
            raise ValueError('State must be (level, trend, seasonal, phase).')

        level, trend, seasonal, phase = state

        level = self._validate_quantiles(level, 'Level quantile function')
        trend = np.asarray(trend, dtype=float)
        seasonal = np.asarray(seasonal, dtype=float)

        if trend.shape != self.x_grid.shape:
            raise ValueError('Trend map must have the same shape as x_grid.')

        if np.any(~np.isfinite(trend)) or np.any(np.diff(trend) <= 0):
            raise ValueError('Trend map must be finite and strictly increasing.')

        expected_shape = (self.m, len(self.x_grid))

        if seasonal.shape != expected_shape:
            raise ValueError(f'Seasonal maps must have shape {expected_shape}.')

        if np.any(~np.isfinite(seasonal)):
            raise ValueError('Seasonal maps must be finite.')

        if np.any(np.diff(seasonal, axis=1) <= 0):
            raise ValueError('Each seasonal map must be strictly increasing.')

        if not isinstance(phase, (int, np.integer)):
            raise ValueError('phase must be an integer.')

        phase = int(phase)

        if phase < 0 or phase >= self.m:
            raise ValueError(f'phase must lie in {{0, ..., {self.m - 1}}}.')

        return level, trend, seasonal, phase

    def _new_history(self, n, state):
        level, _, _, _ = state

        return {
            'level': np.empty((n + 1, len(level))),
            'trend': np.empty((n + 1, len(self.x_grid))),
            'seasonal': np.empty((n + 1, self.m, len(self.x_grid))),
            'phase': np.empty(n + 1, dtype=int),
        }

    @staticmethod
    def _store_state(history, i, state):
        level, trend, seasonal, phase = state

        history['level'][i] = level
        history['trend'][i] = trend
        history['seasonal'][i] = seasonal
        history['phase'][i] = phase

    def initialise(self, y, phase=0):
        """
        Initialise the DHW state from complete seasonal cycles.

        phase is the seasonal position of the first observation in y.
        Since y must contain complete cycles, the next observation after
        the initialisation sample has the same seasonal position.
        """
        y = self._validate_series(y)

        if not isinstance(phase, (int, np.integer)):
            raise ValueError('phase must be an integer.')

        phase = int(phase)

        if phase < 0 or phase >= self.m:
            raise ValueError(f'phase must lie in {{0, ..., {self.m - 1}}}.')

        n, _ = y.shape

        if n % self.m != 0:
            raise ValueError(
                'Initialisation sample must contain complete seasonal cycles.'
            )

        q_season = np.empty((self.m, y.shape[1]))

        for j in range(self.m):
            position = (phase + j) % self.m
            q_season[position] = np.mean(y[j::self.m], axis=0)

        level = np.mean(q_season, axis=0)
        trend = self.x_grid.copy()

        seasonal = np.array([
            transport_map(level, q_season[j], self.x_grid)
            for j in range(self.m)
        ])

        return self._validate_state((level, trend, seasonal, phase))

    def step(self, alpha, beta, gamma, q_obs, state):
        """
        Apply one DHW filtering update.

        Returns the one-step-ahead forecast and the updated state.
        """
        self._validate_params(alpha, beta, gamma)
        level, trend, seasonal, phase = self._validate_state(state)

        q_obs = self._validate_quantiles(q_obs, 'Observed quantile function')

        if q_obs.shape != level.shape:
            raise ValueError(
                'Observed and level quantile functions must have the same shape.'
            )

        S = seasonal[phase]

        q_eta = apply_map(self.x_grid, trend, level)
        q_mu = apply_map(self.x_grid, S, q_eta)

        q_adj = inverse_map(self.x_grid, S, q_obs)

        level_new = (
            (1 - alpha) * q_eta
            + alpha * q_adj
        )

        T_level = transport_map(
            level,
            level_new,
            self.x_grid,
        )

        trend_new = (
            (1 - beta) * trend
            + beta * T_level
        )

        T_season = transport_map(
            q_eta,
            q_obs,
            self.x_grid,
        )

        S_new = (
            (1 - gamma) * S
            + gamma * T_season
        )

        seasonal_new = seasonal.copy()
        seasonal_new[phase] = S_new

        phase_new = (phase + 1) % self.m

        state_new = self._validate_state(
            (level_new, trend_new, seasonal_new, phase_new)
        )

        return q_mu, state_new

    def filter(
        self,
        alpha,
        beta,
        gamma,
        y,
        init,
        return_state=False,
        return_history=False,
    ):
        """
        Filter a distribution-valued time series.

        If return_history=True, the history contains the initial state at
        index 0 and the post-update state after observation t at index t+1.
        """
        self._validate_params(alpha, beta, gamma)
        y = self._validate_series(y)

        level, trend, seasonal, phase = self._validate_state(init)

        if y.shape[1] != len(level):
            raise ValueError(
                'Observed and level quantile functions must have the same length.'
            )

        state = (
            level.copy(),
            trend.copy(),
            seasonal.copy(),
            phase,
        )

        n, k = y.shape
        mu = np.empty((n, k))

        history = None

        if return_history:
            history = self._new_history(n, state)
            self._store_state(history, 0, state)

        for t in range(n):
            mu[t], state = self.step(
                alpha,
                beta,
                gamma,
                y[t],
                state,
            )

            if return_history:
                self._store_state(history, t + 1, state)

        if return_state and return_history:
            return mu, state, history

        if return_state:
            return mu, state

        if return_history:
            return mu, history

        return mu

    def loss(self, params, y, init, start=0):
        """
        Mean one-step-ahead squared Wasserstein prediction loss.
        """
        if len(params) != 3:
            raise ValueError('params must be (alpha, beta, gamma).')

        alpha, beta, gamma = params
        y = self._validate_series(y)

        if not isinstance(start, (int, np.integer)):
            raise ValueError('start must be an integer.')

        start = int(start)

        if start < 0 or start >= len(y):
            raise ValueError('start must index an observation in y.')

        mu = self.filter(
            alpha,
            beta,
            gamma,
            y,
            init,
        )

        return np.mean((y[start:] - mu[start:]) ** 2)

    def fit(
        self,
        y,
        init,
        start=0,
        x0=(0.3, 0.1, 0.3),
    ):
        """
        Estimate alpha, beta, and gamma.

        Optimisation is performed over (alpha, delta, gamma), where
        delta = alpha * beta. x0 uses this same parameterisation.
        """
        y = self._validate_series(y)
        self._validate_state(init)

        if not isinstance(start, (int, np.integer)):
            raise ValueError('start must be an integer.')

        start = int(start)

        if start < 0 or start >= len(y):
            raise ValueError('start must index an observation in y.')

        x0 = np.asarray(x0, dtype=float)

        if x0.shape != (3,) or np.any(~np.isfinite(x0)):
            raise ValueError('x0 must contain finite (alpha, delta, gamma).')

        alpha0, delta0, gamma0 = x0

        if (
            alpha0 <= 0
            or alpha0 > 1
            or delta0 < 0
            or delta0 > alpha0
            or gamma0 < 0
            or gamma0 > 1
        ):
            raise ValueError(
                'x0 must satisfy 0 < alpha <= 1, '
                '0 <= delta <= alpha, and 0 <= gamma <= 1.'
            )

        def objective(x):
            alpha, delta, gamma = x
            beta = delta / alpha

            return self.loss(
                (alpha, beta, gamma),
                y,
                init,
                start=start,
            )

        constraints = {
            'type': 'ineq',
            'fun': lambda x: x[0] - x[1],
        }

        result = minimize(
            objective,
            x0=x0,
            method='SLSQP',
            bounds=[
                (1e-6, 1),
                (0, 1),
                (0, 1),
            ],
            constraints=constraints,
        )

        if not result.success:
            raise RuntimeError(result.message)

        self.alpha = result.x[0]
        self.beta = result.x[1] / result.x[0]
        self.gamma = result.x[2]

        return result

    def predict(
        self,
        y,
        init,
        return_state=False,
        return_history=False,
    ):
        """
        Return fitted one-step-ahead forecasts.
        """
        if self.alpha is None:
            raise RuntimeError('Model not fitted!')

        return self.filter(
            self.alpha,
            self.beta,
            self.gamma,
            y,
            init,
            return_state=return_state,
            return_history=return_history,
        )

    def forecast(self, state, h):
        """
        Produce plug-in forecasts for horizons 1, ..., h.
        """
        if not isinstance(h, (int, np.integer)) or h < 1:
            raise ValueError('h must be a positive integer.')

        level, trend, seasonal, phase = self._validate_state(state)

        k = len(level)
        forecasts = np.empty((h, k))

        q = level.copy()

        for r in range(h):
            q = apply_map(
                self.x_grid,
                trend,
                q,
            )

            j = (phase + r) % self.m

            forecasts[r] = apply_map(
                self.x_grid,
                seasonal[j],
                q,
            )

        return forecasts


class DistHoltWintersSampler:
    def __init__(
        self,
        alpha,
        beta,
        gamma,
        m,
        x_grid,
        err_map,
        init,
    ):
        if not callable(err_map):
            raise ValueError('err_map must be callable.')

        self.model = DistHoltWinters(
            m=m,
            x_grid=x_grid,
        )

        self.model._validate_params(alpha, beta, gamma)

        level, trend, seasonal, phase = self.model._validate_state(init)

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)

        self.err_map = err_map

        self.init = (
            level.copy(),
            trend.copy(),
            seasonal.copy(),
            phase,
        )

    def sample_path(
        self,
        n,
        rng=None,
        return_history=False,
    ):
        """
        Generate a path from the exact DHW recursion.

        err_map must have signature err_map(q_mu, rng) and return an
        increasing quantile function with the same shape as q_mu.
        """
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError('n must be a positive integer.')

        if rng is None:
            rng = np.random.default_rng()

        level, trend, seasonal, phase = self.init

        state = (
            level.copy(),
            trend.copy(),
            seasonal.copy(),
            phase,
        )

        k = len(level)

        y = np.empty((n, k))
        mu = np.empty((n, k))

        history = None

        if return_history:
            history = self.model._new_history(n, state)
            self.model._store_state(history, 0, state)

        for t in range(n):
            q_mu = self.model.forecast(
                state,
                h=1,
            )[0]

            q_obs = self.err_map(
                q_mu.copy(),
                rng,
            )

            q_obs = self.model._validate_quantiles(
                q_obs,
                'Sampled quantile function',
            )

            if q_obs.shape != q_mu.shape:
                raise ValueError(
                    'err_map must return a quantile function '
                    'with the same shape as q_mu.'
                )

            y[t] = q_obs

            mu[t], state = self.model.step(
                self.alpha,
                self.beta,
                self.gamma,
                q_obs,
                state,
            )

            if return_history:
                self.model._store_state(history, t + 1, state)

        if return_history:
            return y, mu, history

        return y, mu
