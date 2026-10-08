import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator
from scipy.stats import gaussian_kde


def quantile_to_density(q_vals, p_grid, n_eval=2000, eps=1e-6):
    """Convert a discretised quantile function into a density curve."""
    q_vals = np.asarray(q_vals, dtype=float)
    p_grid = np.asarray(p_grid, dtype=float)

    if q_vals.ndim != 1 or p_grid.ndim != 1:
        raise ValueError('q_vals and p_grid must be one-dimensional.')
    if q_vals.shape != p_grid.shape:
        raise ValueError('q_vals and p_grid must have the same shape.')
    if len(q_vals) < 3:
        raise ValueError('At least three quantile points are required.')
    if np.any(~np.isfinite(q_vals)) or np.any(~np.isfinite(p_grid)):
        raise ValueError('q_vals and p_grid must be finite.')
    if np.any(np.diff(p_grid) <= 0):
        raise ValueError('p_grid must be strictly increasing.')
    if np.any(np.diff(q_vals) <= 0):
        raise ValueError('q_vals must be strictly increasing.')
    if p_grid[0] < 0 or p_grid[-1] > 1:
        raise ValueError('p_grid must lie in [0, 1].')
    if not isinstance(n_eval, (int, np.integer)) or n_eval < 2:
        raise ValueError('n_eval must be an integer of at least 2.')
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be positive and finite.')

    q_func = PchipInterpolator(p_grid, q_vals)
    p_fine = np.linspace(p_grid[0], p_grid[-1], n_eval)
    x = q_func(p_fine)
    dqdp = q_func.derivative()(p_fine)
    f = 1.0 / np.maximum(dqdp, eps)
    return x, f


def kde_to_density(vals, n_eval=2000, bw_method=None, pad_frac=0.05):
    """Convert sample values, or sparse quantile ordinates, into a KDE curve."""
    vals = np.asarray(vals, dtype=float)

    if vals.ndim != 1:
        raise ValueError('vals must be one-dimensional.')
    if len(vals) < 2:
        raise ValueError('At least two values are required.')
    if np.any(~np.isfinite(vals)):
        raise ValueError('vals must be finite.')
    if np.all(vals == vals[0]):
        raise ValueError('KDE is not well-defined for constant values.')
    if not isinstance(n_eval, (int, np.integer)) or n_eval < 2:
        raise ValueError('n_eval must be an integer of at least 2.')
    if not np.isfinite(pad_frac) or pad_frac < 0:
        raise ValueError('pad_frac must be nonnegative and finite.')

    kde = gaussian_kde(vals, bw_method=bw_method)
    x_min = np.min(vals)
    x_max = np.max(vals)
    pad = pad_frac * (x_max - x_min)
    x = np.linspace(x_min - pad, x_max + pad, n_eval)
    return x, kde(x)


def plot_density_path(
    y_path,
    p_grid=None,
    density_method='quantile',
    width_scale=1.2,
    n_eval=2000,
    normalise_width=True,
    draw_baseline=False,
    baseline_width=1.0,
    kde_bw_method=None,
    kde_pad_frac=0.05,
    facecolor=None,
    edgecolor=None,
    alpha=0.35,
    linewidth=1.0,
    ref_lines=None,
    xlabel='t',
    ylabel='x',
    title=None,
    figsize=(10, 4),
    xtick_step=1,
    ax=None,
):
    """Plot a sequence of distributions as sideways density curves."""
    y_path = np.asarray(y_path, dtype=float)

    if y_path.ndim != 2:
        raise ValueError('y_path must be a two-dimensional array.')
    if np.any(~np.isfinite(y_path)):
        raise ValueError('y_path must be finite.')
    if density_method not in {'quantile', 'kde'}:
        raise ValueError("density_method must be either 'quantile' or 'kde'.")
    if density_method == 'quantile' and p_grid is None:
        raise ValueError("p_grid is required when density_method='quantile'.")
    if not np.isfinite(width_scale) or width_scale <= 0:
        raise ValueError('width_scale must be positive and finite.')
    if not isinstance(xtick_step, (int, np.integer)) or xtick_step < 1:
        raise ValueError('xtick_step must be a positive integer.')

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']
    edgecolor = colours[0] if edgecolor is None else edgecolor
    facecolor = edgecolor if facecolor is None else facecolor
    T = y_path.shape[0]

    for t in range(T - 1, -1, -1):
        if density_method == 'quantile':
            yy, ff = quantile_to_density(y_path[t], p_grid, n_eval=n_eval)
        else:
            yy, ff = kde_to_density(
                y_path[t],
                n_eval=n_eval,
                bw_method=kde_bw_method,
                pad_frac=kde_pad_frac,
            )

        if normalise_width:
            max_density = np.max(ff)
            if not np.isfinite(max_density) or max_density <= 0:
                raise ValueError('Density must have a positive finite maximum.')
            ff_scaled = width_scale * ff / max_density
        else:
            ff_scaled = width_scale * ff

        center = t + 1
        xx = center + ff_scaled
        ax.fill_betweenx(
            yy,
            center,
            xx,
            facecolor=facecolor,
            edgecolor=None,
            linewidth=0,
            alpha=alpha,
            zorder=T - t,
        )
        ax.plot(xx, yy, color=edgecolor, linewidth=linewidth, zorder=T - t + 0.05)

        if draw_baseline:
            ax.plot(
                [center, xx[0]],
                [yy[0], yy[0]],
                color=edgecolor,
                linewidth=baseline_width,
                zorder=T - t + 0.1,
            )

    if ref_lines is not None:
        for yref in ref_lines:
            ax.axhline(yref, linestyle='--', linewidth=0.8)

    ax.set_xlim(0.5, T + 1.5)
    ax.set_xticks(np.arange(1, T + 1, xtick_step))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def _validate_history_grid(history, x_grid, component):
    if not isinstance(history, dict):
        raise ValueError('history must be a dictionary.')
    if component not in history:
        raise ValueError(f"history does not contain '{component}'.")

    x_grid = np.asarray(x_grid, dtype=float)
    if x_grid.ndim != 1 or len(x_grid) < 2:
        raise ValueError('x_grid must be one-dimensional with at least two points.')
    if np.any(~np.isfinite(x_grid)) or np.any(np.diff(x_grid) <= 0):
        raise ValueError('x_grid must be finite and strictly increasing.')

    maps = np.asarray(history[component], dtype=float)
    if np.any(~np.isfinite(maps)):
        raise ValueError('Map history must be finite.')
    return x_grid, maps


def _default_times(n_state, n_show):
    return np.unique(np.linspace(0, n_state - 1, min(n_show, n_state), dtype=int))


def plot_map_history(
    history,
    x_grid,
    component='trend',
    times=None,
    season=None,
    displacement=True,
    xlim=None,
    xlabel='x',
    title=None,
    figsize=(6, 4),
    linewidth=1.2,
    alpha=0.9,
    ax=None,
):
    """Plot selected trend maps, or one seasonal map, through time."""
    if component not in {'trend', 'seasonal'}:
        raise ValueError("component must be either 'trend' or 'seasonal'.")

    x_grid, maps = _validate_history_grid(history, x_grid, component)

    if component == 'trend':
        if maps.ndim != 2 or maps.shape[1] != len(x_grid):
            raise ValueError("history['trend'] must have shape (n_state, len(x_grid)).")
        n_state = maps.shape[0]
    else:
        if maps.ndim != 3 or maps.shape[2] != len(x_grid):
            raise ValueError("history['seasonal'] must have shape (n_state, m, len(x_grid)).")
        if not isinstance(season, (int, np.integer)):
            raise ValueError("season must be supplied when component='seasonal'.")
        season = int(season)
        if season < 0 or season >= maps.shape[1]:
            raise ValueError('season is outside the available seasonal positions.')
        n_state = maps.shape[0]

    times = _default_times(n_state, 5) if times is None else np.asarray(times, dtype=int)
    if times.ndim != 1 or len(times) < 1 or np.any((times < 0) | (times >= n_state)):
        raise ValueError('times contains an invalid state-history index.')

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for t in times:
        map_vals = maps[t] if component == 'trend' else maps[t, season]
        y = map_vals - x_grid if displacement else map_vals
        ax.plot(x_grid, y, label=f't={t}', linewidth=linewidth, alpha=alpha)

    if displacement:
        ax.axhline(0, color='0.5', linestyle='--', linewidth=0.8)
        ylabel = 'T(x) - x'
    else:
        ax.plot(x_grid, x_grid, color='0.5', linestyle='--', linewidth=0.8)
        ylabel = 'T(x)'

    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is None:
        if component == 'trend':
            title = 'Trend displacement history' if displacement else 'Trend map history'
        else:
            title = (
                f'Seasonal displacement history: position {season}'
                if displacement
                else f'Seasonal map history: position {season}'
            )
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_seasonal_cycle(
    history,
    x_grid,
    time=-1,
    displacement=True,
    xlim=None,
    season_labels=None,
    xlabel='x',
    title=None,
    figsize=(6, 4),
    linewidth=1.2,
    alpha=0.9,
    ax=None,
):
    """Plot all seasonal maps at one filtered state."""
    x_grid, seasonal = _validate_history_grid(history, x_grid, 'seasonal')
    if seasonal.ndim != 3 or seasonal.shape[2] != len(x_grid):
        raise ValueError("history['seasonal'] must have shape (n_state, m, len(x_grid)).")
    if not isinstance(time, (int, np.integer)):
        raise ValueError('time must be an integer state-history index.')

    n_state, m, _ = seasonal.shape
    time = int(time)
    if time < 0:
        time += n_state
    if time < 0 or time >= n_state:
        raise ValueError('time is outside the available state history.')

    if season_labels is None:
        season_labels = [f'Season {j + 1}' for j in range(m)]
    else:
        season_labels = list(season_labels)
        if len(season_labels) != m:
            raise ValueError('season_labels must have one label per seasonal position.')

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    for j in range(m):
        map_vals = seasonal[time, j]
        y = map_vals - x_grid if displacement else map_vals
        ax.plot(x_grid, y, label=season_labels[j], linewidth=linewidth, alpha=alpha)

    if displacement:
        ax.axhline(0, color='0.5', linestyle='--', linewidth=0.8)
        ylabel = 'S_j(x) - x'
    else:
        ax.plot(x_grid, x_grid, color='0.5', linestyle='--', linewidth=0.8)
        ylabel = 'S_j(x)'

    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f'Seasonal cycle at state {time}' if title is None else title)
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_seasonal_history(
    history,
    x_grid,
    times=None,
    displacement=True,
    xlim=None,
    season_labels=None,
    time_labels=None,
    linestyles=None,
    xlabel='x',
    title=None,
    figsize=(7, 4.5),
    linewidth=1.2,
    alpha=0.9,
    ax=None,
):
    """Plot the evolution of the complete seasonal cycle through time."""
    x_grid, seasonal = _validate_history_grid(history, x_grid, 'seasonal')
    if seasonal.ndim != 3 or seasonal.shape[2] != len(x_grid):
        raise ValueError("history['seasonal'] must have shape (n_state, m, len(x_grid)).")

    n_state, m, _ = seasonal.shape
    times = _default_times(n_state, 3) if times is None else np.asarray(times, dtype=int)
    if times.ndim != 1 or len(times) < 1 or np.any((times < 0) | (times >= n_state)):
        raise ValueError('times contains an invalid state-history index.')

    if season_labels is None:
        season_labels = [f'Season {j + 1}' for j in range(m)]
    else:
        season_labels = list(season_labels)
        if len(season_labels) != m:
            raise ValueError('season_labels must have one label per seasonal position.')

    if time_labels is None:
        time_labels = [f't={t}' for t in times]
    else:
        time_labels = list(time_labels)
        if len(time_labels) != len(times):
            raise ValueError('time_labels must have one label per selected time.')

    if linestyles is None:
        default_styles = [':', '-.', '--', '-']
        if len(times) > len(default_styles):
            raise ValueError('More than four selected times require explicit linestyles.')
        linestyles = default_styles[-len(times):]
    else:
        linestyles = list(linestyles)
        if len(linestyles) != len(times):
            raise ValueError('linestyles must have one entry per selected time.')

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    colours = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    if not colours:
        raise RuntimeError('No colours are available in the current Matplotlib property cycle.')

    for j in range(m):
        colour = colours[j % len(colours)]
        for k, t in enumerate(times):
            map_vals = seasonal[t, j]
            y = map_vals - x_grid if displacement else map_vals
            ax.plot(
                x_grid,
                y,
                color=colour,
                linestyle=linestyles[k],
                linewidth=linewidth,
                alpha=alpha,
            )

    if displacement:
        ax.axhline(0, color='0.5', linestyle='--', linewidth=0.8)
        ylabel = 'S_j(x) - x'
    else:
        ax.plot(x_grid, x_grid, color='0.5', linestyle='--', linewidth=0.8)
        ylabel = 'S_j(x)'

    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title('Seasonal cycle history' if title is None else title)

    season_handles = [
        Line2D(
            [0],
            [0],
            color=colours[j % len(colours)],
            linestyle='-',
            linewidth=linewidth,
            label=season_labels[j],
        )
        for j in range(m)
    ]
    time_handles = [
        Line2D(
            [0],
            [0],
            color='black',
            linestyle=linestyles[k],
            linewidth=linewidth,
            label=time_labels[k],
        )
        for k in range(len(times))
    ]

    season_legend = ax.legend(handles=season_handles, title='Season', loc='lower left')
    ax.add_artist(season_legend)
    ax.legend(handles=time_handles, title='State', loc='upper right')
    fig.tight_layout()
    return fig, ax
