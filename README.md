# dhwsmooth

Python implementation of **Distributional Holt--Winters (DHW)** smoothing and forecasting for one-dimensional distribution-valued time series in Wasserstein space.

The package is under active development alongside the accompanying research paper.

## Core components

- `dhwsmooth.core`: DHW filtering, estimation, forecasting, simulation, and optional state-history recording.
- `dhwsmooth.maps`: one-dimensional transport-map interpolation, inversion, and Wasserstein loss utilities.
- `dhwsmooth.plot`: visualisation of distribution-valued paths and filtered trend/seasonal transport maps.

## Minimal example

```python
import numpy as np

from dhwsmooth.core import DistHoltWinters

x_grid = np.linspace(-20, 20, 4001)
model = DistHoltWinters(m=4, x_grid=x_grid)

# y_init and y are arrays whose rows are discretised quantile functions.
init = model.initialise(y_init)
result = model.fit(y, init)
mu, state, history = model.predict(
    y,
    init,
    return_state=True,
    return_history=True,
)
forecast = model.forecast(state, h=4)
```

## Numerical representation

Distributions are represented by discretised quantile functions. Evolving trend and seasonal transport maps are represented on a fixed value grid. Between map knots, interpolation is piecewise linear. Outside the stored knot range, the boundary displacement is continued with unit slope.

## Testing

```bash
pip install -e ".[test]"
pytest
```

The tests include map-level numerical checks, reduction to classical additive Holt--Winters under translation maps, sampler reproducibility, state-history alignment, and plotting diagnostics.
