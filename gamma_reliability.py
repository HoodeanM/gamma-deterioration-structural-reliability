"""
Stochastic Gamma-Process Deterioration & Time-Dependent Structural Reliability.

Models monotonic structural degradation (e.g., RC bridge-column capacity loss)
using a non-stationary Gamma process, computes time-dependent failure probability
Pf(t) and reliability index beta(t) via both analytical Gamma-CDF integration and
Monte Carlo simulation, and optimizes preventive intervention intervals under
renewal-based life-cycle cost analysis.

References:
    - van Noortwijk, J. M. (2009). A survey of the application of gamma processes
      in maintenance. Reliability Engineering & System Safety, 94(1), 2-21.
    - Pandey, M. D., Yuan, X.-X., & van Noortwijk, J. M. (2009). The influence
      of temporal uncertainty of deterioration on life-cycle management of
      structures. Structure and Infrastructure Engineering, 5(2), 145-156.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.stats import gamma, norm


@dataclass
class GammaProcessConfig:
    """Parameters for non-stationary Gamma deterioration X(t) ~ Gamma(a * t^b, scale=1/lam)."""
    a: float = 0.032          # Shape-rate multiplier
    b: float = 1.30           # Power-law time exponent (>1 = accelerating degradation)
    lam: float = 15.0          # Inverse scale (rate) parameter
    threshold: float = 0.30   # Critical capacity-loss limit state (30% loss)
    horizon_yr: float = 50.0  # Service-life horizon (years)
    dt_yr: float = 0.5        # Time step (years)


def simulate_gamma_paths(
    cfg: GammaProcessConfig, n_paths: int = 5000, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate independent monotonic Gamma-process deterioration trajectories."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, cfg.horizon_yr + 1e-9, cfg.dt_yr)
    shape_t = cfg.a * (t ** cfg.b)
    d_shape = np.diff(shape_t)
    scale = 1.0 / cfg.lam

    increments = np.zeros((n_paths, len(t)), dtype=np.float64)
    for k, da in enumerate(d_shape, start=1):
        increments[:, k] = rng.gamma(shape=da, scale=scale, size=n_paths)
    paths = np.cumsum(increments, axis=1)
    return t, paths


def analytical_reliability(cfg: GammaProcessConfig, t: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute exact analytical failure probability Pf(t) and reliability index beta(t)."""
    scale = 1.0 / cfg.lam
    pf = np.zeros_like(t, dtype=np.float64)
    mean_x = np.zeros_like(t, dtype=np.float64)
    q05 = np.zeros_like(t, dtype=np.float64)
    q95 = np.zeros_like(t, dtype=np.float64)

    for i, ti in enumerate(t):
        if ti <= 0.0:
            continue
        alpha_t = cfg.a * (ti ** cfg.b)
        dist = gamma(a=alpha_t, scale=scale)
        pf[i] = float(dist.sf(cfg.threshold))
        mean_x[i] = float(dist.mean())
        q05[i] = float(dist.ppf(0.05))
        q95[i] = float(dist.ppf(0.95))

    pf_clipped = np.clip(pf, 1e-12, 1.0 - 1e-12)
    beta = -norm.ppf(pf_clipped)
    return {
        "t": t,
        "pf_analytical": pf,
        "beta_analytical": beta,
        "mean_x": mean_x,
        "q05": q05,
        "q95": q95,
    }


def optimize_preventive_interval(
    cfg: GammaProcessConfig,
    cost_preventive: float = 1.0,
    cost_failure: float = 10.0,
    tp_grid: np.ndarray | None = None,
) -> Dict[str, object]:
    """
    Age-based renewal life-cycle cost optimization:
        E[Cost Rate(Tp)] = (Cp * R(Tp) + Cf * F(Tp)) / integral_0^Tp R(u) du
    where F(t) = P(X(t) >= threshold) and R(t) = 1 - F(t).
    """
    if tp_grid is None:
        tp_grid = np.linspace(5.0, cfg.horizon_yr, 91)

    t_fine = np.linspace(0.0, float(tp_grid[-1]), 1001)
    rel_fine = analytical_reliability(cfg, t_fine)
    survival_fine = 1.0 - rel_fine["pf_analytical"]

    cost_rates = np.zeros_like(tp_grid, dtype=np.float64)
    for idx, tp in enumerate(tp_grid):
        mask = t_fine <= tp
        t_sub = t_fine[mask]
        s_sub = survival_fine[mask]
        r_tp = float(s_sub[-1])
        f_tp = 1.0 - r_tp
        expected_cycle_len = float(np.trapezoid(s_sub, t_sub))
        expected_cycle_cost = cost_preventive * r_tp + cost_failure * f_tp
        cost_rates[idx] = expected_cycle_cost / max(expected_cycle_len, 1e-6)

    best_idx = int(np.argmin(cost_rates))
    return {
        "tp_grid": tp_grid,
        "cost_rates": cost_rates,
        "optimal_tp_yr": float(tp_grid[best_idx]),
        "min_cost_rate": float(cost_rates[best_idx]),
    }


if __name__ == "__main__":
    cfg = GammaProcessConfig()
    t, paths = simulate_gamma_paths(cfg, n_paths=5000, seed=2026)
    ana = analytical_reliability(cfg, t)
    pf_mc_50 = float(np.mean(paths[:, -1] >= cfg.threshold))
    opt = optimize_preventive_interval(cfg, cost_preventive=1.0, cost_failure=10.0)
    print(
        f"At t={cfg.horizon_yr:.0f} yr | Analytical Pf={ana['pf_analytical'][-1]:.4f} "
        f"(MC Pf={pf_mc_50:.4f}) | beta={ana['beta_analytical'][-1]:.2f}"
    )
    print(
        f"Optimal Preventive Interval (Cf/Cp=10): Tp* = {opt['optimal_tp_yr']:.1f} yr "
        f"| Min Cost Rate = {opt['min_cost_rate']:.4f} Cp/yr"
    )
