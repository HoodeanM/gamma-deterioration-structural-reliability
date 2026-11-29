"""Unit tests verifying Gamma-process simulation, analytical Pf(t), and cost optimization."""

import numpy as np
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
