"""Test time and space broadcasting at the SPLASH interfaces."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from pyrealm.core.calendar import Calendar
from pyrealm.splash.solar import DailySolarFluxes
from pyrealm.splash.splash import SplashModel


@pytest.mark.parametrize("time_dim", ["time", "day"])
@pytest.mark.parametrize("model", [SplashModel, DailySolarFluxes])
def test_gridded_inputs(model, time_dim):
    """Compare named inputs with explicitly broadcast NumPy inputs."""
    dates = np.arange("2001-01-01", "2001-01-06", dtype="datetime64[D]")
    grid = xr.DataArray(
        np.arange(30.0).reshape(5, 2, 3),
        dims=(time_dim, "lat", "lon"),
        coords={time_dim: dates, "lat": [35.0, 48.0], "lon": [1.0, 3.0, 7.0]},
    )
    elevation = 100 * grid.lat + grid.lon
    calendar = Calendar(dates if time_dim == "time" else grid[time_dim])
    rain = {"precipitation": np.array(2.0)} if model is SplashModel else {}
    actual = model(
        dates=calendar,
        latitude=grid.lat,
        elevation=elevation,
        temperature=grid,
        sunshine_fraction=xr.DataArray(0.6),
        **rain,
    )
    expected = model(
        dates=Calendar(dates),
        latitude=grid.lat.to_numpy()[None, :, None],
        elevation=elevation.to_numpy()[None, :, :],
        temperature=grid.to_numpy(),
        sunshine_fraction=np.array([0.6]),
        **rain,
    )
    assert actual.dims == list(grid.dims)
    assert actual.shape == grid.shape
    assert calendar.dims == ([] if time_dim == "time" else [time_dim])
    if model is SplashModel:
        assert_allclose(actual.temperature, grid.to_numpy())
        assert_allclose(
            actual.latitude, np.broadcast_to(grid.lat.values[None, :, None], (5, 2, 1))
        )
        assert_allclose(actual.elevation, np.broadcast_to(elevation.values, grid.shape))
        assert_allclose(actual.evap.daily_pet, expected.evap.daily_pet)
        initial = np.full((2, 3), 50.0)
        assert_allclose(
            actual.calculate_soil_moisture(initial),
            expected.calculate_soil_moisture(initial),
        )
    else:
        assert_allclose(actual.net_longwave_radiation, expected.net_longwave_radiation)
