"""
Generate publication-quality figures for the Gamma-process structural reliability
and life-cycle maintenance optimisation study.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gamma_reliability import (
    GammaProcessConfig,
    simulate_gamma_paths,
    analytical_reliability,
    optimize_preventive_interval,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_deterioration_and_reliability(cfg: GammaProcessConfig) -> None:
    t, paths = simulate_gamma_paths(cfg, n_paths=5000, seed=2026)
    ana = analytical_reliability(cfg, t)
    pf_mc = np.mean(paths >= cfg.threshold, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)

    # Panel A: Stochastic Gamma Deterioration Trajectories
    for k in range(35):
        axes[0].plot(t, paths[k] * 100.0, color="#7F8C8D", alpha=0.22, linewidth=0.8)
    axes[0].fill_between(t, ana["q05"] * 100.0, ana["q95"] * 100.0, color="#1F497D", alpha=0.18, label="5th–95th Percentile Band")
    axes[0].plot(t, ana["mean_x"] * 100.0, color="#1F497D", linewidth=2.3, label="Analytical Mean $E[X(t)]$")
    axes[0].axhline(cfg.threshold * 100.0, color="#C0392B", linestyle="--", linewidth=1.8, label=f"Critical Limit State ({cfg.threshold*100:.0f}%)")
    axes[0].set_title("Stochastic Gamma-Process Deterioration", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Service Life $t$ (years)", fontsize=10)
    axes[0].set_ylabel("Cumulative Deterioration $X(t)$ (%)", fontsize=10)
    axes[0].set_xlim(0, cfg.horizon_yr)
    upper = max(np.max(ana["q95"]), np.max(paths[:35]), cfg.threshold)
    axes[0].set_ylim(0, 105.0 * upper)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Time-Dependent Threshold-Exceedance Probability & Reliability Index
    ax_l = axes[1]
    ax_r = ax_l.twinx()
    l1, = ax_l.plot(t, ana["pf_analytical"], color="#1F497D", linewidth=2.3, label="Analytical $P_f(t)$")
    mc_idx = np.unique(np.r_[np.arange(0, len(t), 4), len(t) - 1])
    l2, = ax_l.plot(t[mc_idx], pf_mc[mc_idx], "o", color="#C0504D", markersize=4.5, alpha=0.85, label="Monte Carlo $P_f(t)$ (N=5,000)")
    valid = np.isfinite(ana["beta_analytical"])
    l3, = ax_r.plot(t[valid], ana["beta_analytical"][valid], "--", color="#2E8B57", linewidth=2.0, label="Reliability Index $\\beta(t)$")

    ax_l.set_title("Threshold Exceedance and Reliability Index", fontsize=10.5, fontweight="bold")
    ax_l.set_xlabel("Service Life $t$ (years)", fontsize=10)
    ax_l.set_ylabel("Threshold-Exceedance Probability $P_f(t)$", color="#1F497D", fontsize=10)
    ax_r.set_ylabel("Reliability Index $\\beta(t)$", color="#2E8B57", fontsize=10)
    ax_l.set_xlim(0, cfg.horizon_yr)
    ax_l.set_ylim(-0.02, 1.02)
    ax_r.axhline(0.0, color="grey", linestyle=":", linewidth=0.8)
    ax_r.margins(y=0.1)
    ax_l.grid(True, linestyle="--", alpha=0.35)
    ax_l.spines["top"].set_visible(False)
    ax_r.spines["top"].set_visible(False)
    ax_l.legend([l1, l2, l3], ["Analytical $P_f(t)$", "Monte Carlo $P_f(t)$ (N=5,000)", "Reliability Index $\\beta(t)$"], frameon=False, fontsize=8.3, loc="center left")

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "gamma_deterioration_and_reliability.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_lifecycle_optimization(cfg: GammaProcessConfig) -> None:
    ratios = [(5.0, "#2E8B57"), (10.0, "#1F497D"), (20.0, "#C0392B")]
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)

    for cf_ratio, col in ratios:
        opt = optimize_preventive_interval(cfg, cost_preventive=1.0, cost_failure=cf_ratio)
        ax.plot(
            opt["tp_grid"],
            opt["cost_rates"],
            color=col,
            linewidth=2.2,
            label=f"$C_f / C_p = {int(cf_ratio)}$  ($T_p^* = {opt['optimal_tp_yr']:.1f}$ yr, min = {opt['min_cost_rate']:.3f})",
        )
        ax.scatter([opt["optimal_tp_yr"]], [opt["min_cost_rate"]], color=col, s=55, zorder=5, edgecolors="white", linewidth=0.8)

    ax.set_title("Renewal-Based Preventive Intervention Optimisation", fontsize=11, fontweight="bold")
    ax.set_xlabel("Preventive Intervention Interval $T_p$ (years)", fontsize=10)
    ax.set_ylabel("Expected Life-Cycle Cost Rate ($C_p$ / year)", fontsize=10)
    ax.set_xlim(min(5.0, cfg.horizon_yr / 2.0), cfg.horizon_yr)
    ax.set_ylim(0, None)
    ax.margins(y=0.18)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "lifecycle_cost_optimization.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    cfg = GammaProcessConfig()
    plot_deterioration_and_reliability(cfg)
    plot_lifecycle_optimization(cfg)
