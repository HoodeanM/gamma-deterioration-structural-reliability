"""
Stochastic Gamma-Process Deterioration & Time-Dependent Structural Reliability.

Models monotonic structural degradation (e.g., RC bridge-column capacity loss)
using a non-stationary Gamma process, computes time-dependent failure probability
Pf(t) and reliability index beta(t) via both analytical Gamma-CDF integration and
Monte Carlo simulation, and optimises preventive intervention intervals under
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
from scipy.integrate import quad


@dataclass
class GammaProcessConfig:
    """Parameters for non-stationary Gamma deterioration X(t) ~ Gamma(a * t^b, scale=1/lam)."""
    a: float = 0.032          # Shape-rate multiplier
    b: float = 1.30           # Power-law time exponent (>1 = accelerating degradation)
    lam: float = 15.0          # Inverse scale (rate) parameter
    threshold: float = 0.30   # Illustrative critical deterioration threshold
    horizon_yr: float = 50.0  # Service-life horizon (years)
    dt_yr: float = 0.5        # Time step (years)

    def __post_init__(self) -> None:
        for name in ("a", "b", "lam", "threshold", "horizon_yr", "dt_yr"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")


def simulate_gamma_paths(
    cfg: GammaProcessConfig, n_paths: int = 5000, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate independent monotonic Gamma-process deterioration trajectories."""
    if isinstance(n_paths, (bool, np.bool_)) or not isinstance(n_paths, (int, np.integer)):
        raise TypeError("n_paths must be an integer.")
    if n_paths <= 0:
        raise ValueError("n_paths must be positive.")
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, cfg.horizon_yr, cfg.dt_yr)
    t = np.append(t[t < cfg.horizon_yr], cfg.horizon_yr)
    shape_t = cfg.a * (t ** cfg.b)
    d_shape = np.diff(shape_t)
    scale = 1.0 / cfg.lam

    increments = np.zeros((n_paths, len(t)), dtype=np.float64)
    for k, da in enumerate(d_shape, start=1):
        increments[:, k] = rng.gamma(shape=da, scale=scale, size=n_paths)
    paths = np.cumsum(increments, axis=1)
    return t, paths


def analytical_reliability(cfg: GammaProcessConfig, t: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute analytical threshold-exceedance probability Pf(t) and reliability index beta(t)."""
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or t.size == 0 or np.any(~np.isfinite(t)) or np.any(t < 0):
        raise ValueError("t must be a non-empty, finite, non-negative 1-D array.")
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

    beta = norm.isf(pf)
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
    Age-based renewal life-cycle cost optimisation:
        E[Cost Rate(Tp)] = (Cp * R(Tp) + Cf * F(Tp)) / integral_0^Tp R(u) du
    where F(t) = P(X(t) >= threshold) and R(t) = 1 - F(t).
    """
    for name, value in (("cost_preventive", cost_preventive),
                        ("cost_failure", cost_failure)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if tp_grid is None:
        lower = min(5.0, cfg.horizon_yr / 2.0)
        tp_grid = np.linspace(lower, cfg.horizon_yr, 91)
    tp_grid = np.asarray(tp_grid, dtype=float)
    if (tp_grid.ndim != 1 or tp_grid.size == 0
            or np.any(~np.isfinite(tp_grid)) or np.any(tp_grid <= 0)
            or np.any(tp_grid > cfg.horizon_yr)
            or np.any(np.diff(tp_grid) <= 0)):
        raise ValueError("tp_grid must be finite, positive, strictly increasing "
                         "and within the specified horizon.")

    def survival(t: float) -> float:
        if t == 0.0:
            return 1.0
        return float(gamma.cdf(cfg.threshold, a=cfg.a * t**cfg.b,
                               scale=1.0 / cfg.lam))

    cost_rates = np.zeros_like(tp_grid, dtype=np.float64)
    for idx, tp in enumerate(tp_grid):
        r_tp = survival(tp)
        f_tp = float(gamma.sf(cfg.threshold, a=cfg.a * tp**cfg.b,
                              scale=1.0 / cfg.lam))
        expected_cycle_len, _ = quad(survival, 0.0, tp, epsabs=0.0, epsrel=1e-9)
        if not np.isfinite(expected_cycle_len) or expected_cycle_len <= 0:
            raise ArithmeticError("Invalid expected renewal cycle length.")
        expected_cycle_cost = cost_preventive * r_tp + cost_failure * f_tp
        cost_rates[idx] = expected_cycle_cost / expected_cycle_len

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
        f"At t={cfg.horizon_yr:g} yr | Analytical Pf={ana['pf_analytical'][-1]:.4f} "
        f"(MC Pf={pf_mc_50:.4f}) | beta={ana['beta_analytical'][-1]:.2f}"
    )
    print(
        f"Optimal Preventive Interval (Cf/Cp=10): Tp* = {opt['optimal_tp_yr']:.1f} yr "
        f"| Min Cost Rate = {opt['min_cost_rate']:.4f} Cp/yr"
    )
