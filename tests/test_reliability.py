"""Unit tests verifying Gamma-process simulation, analytical Pf(t), and cost optimisation."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import gamma
from gamma_reliability import (
    GammaProcessConfig,
    simulate_gamma_paths,
    analytical_reliability,
    optimize_preventive_interval,
)


def test_mc_matches_analytical_gamma_pf():
    cfg = GammaProcessConfig()
    t, paths = simulate_gamma_paths(cfg, n_paths=6000, seed=2026)
    ana = analytical_reliability(cfg, t)
    pf_mc = np.mean(paths >= cfg.threshold, axis=0)
    # Monte Carlo should match analytical Pf(t) within 2% across the 50-year horizon
    assert np.max(np.abs(pf_mc - ana["pf_analytical"])) < 0.02
    assert np.all(np.diff(ana["pf_analytical"]) >= -1e-12)


def test_higher_failure_cost_shortens_optimal_interval():
    cfg = GammaProcessConfig()
    opt_low = optimize_preventive_interval(cfg, cost_preventive=1.0, cost_failure=5.0)
    opt_high = optimize_preventive_interval(cfg, cost_preventive=1.0, cost_failure=20.0)
    assert opt_high["optimal_tp_yr"] < opt_low["optimal_tp_yr"]


def test_non_grid_horizon_and_monotonic_paths():
    cfg = GammaProcessConfig(horizon_yr=50.2, dt_yr=0.5)
    t, paths = simulate_gamma_paths(cfg, n_paths=100)
    assert t[-1] == cfg.horizon_yr
    assert np.all(np.diff(t) > 0)
    assert np.all(np.diff(paths, axis=1) >= 0)


def test_boundary_and_negative_reliability_index():
    rel = analytical_reliability(GammaProcessConfig(), [0.0, 50.0])
    assert rel["pf_analytical"][0] == 0
    assert np.isposinf(rel["beta_analytical"][0])
    assert rel["beta_analytical"][1] < 0


@pytest.mark.parametrize("kwargs", [{"lam": 0}, {"b": -1}, {"dt_yr": 0}, {"a": np.nan}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        GammaProcessConfig(**kwargs)


@pytest.mark.parametrize("grid", [[], [0], [10, 5], [np.nan], [51]])
def test_invalid_grid(grid):
    with pytest.raises(ValueError):
        optimize_preventive_interval(GammaProcessConfig(), tp_grid=grid)


def test_off_grid_cost_against_direct_quadrature():
    cfg = GammaProcessConfig()
    tp = 22.03
    def survival(t):
        return 1.0 if t == 0 else gamma.cdf(cfg.threshold, cfg.a*t**cfg.b, scale=1/cfg.lam)
    r = survival(tp)
    expected = (r + 10*(1-r)) / quad(survival, 0, tp)[0]
    opt = optimize_preventive_interval(cfg, tp_grid=[tp, 35.0])
    assert np.isclose(opt["cost_rates"][0], expected, rtol=1e-8)


def test_short_horizon_and_invalid_path_count():
    cfg = GammaProcessConfig(horizon_yr=0.2)
    t, paths = simulate_gamma_paths(cfg, n_paths=2)
    assert np.array_equal(t, [0.0, 0.2])
    assert np.isfinite(optimize_preventive_interval(cfg)["min_cost_rate"])
    with pytest.raises(ValueError):
        simulate_gamma_paths(cfg, n_paths=0)
    with pytest.raises(ValueError):
        analytical_reliability(cfg, [-1])
    with pytest.raises(ValueError):
        optimize_preventive_interval(cfg, cost_failure=0)
