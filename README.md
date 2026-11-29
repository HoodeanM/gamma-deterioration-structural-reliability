# Stochastic Gamma-Process Deterioration & Time-Dependent Structural Reliability (Python)

A clean, reproducible Python benchmark modelling **monotonic structural deterioration** (such as RC bridge-column capacity loss) via a **non-stationary Gamma process**, evaluating **time-dependent failure probability $P_f(t)$ and reliability index $\beta(t)$**, and solving **renewal-based preventive maintenance optimization** over a 50-year service life.

## Formulation

Cumulative structural deterioration $X(t)$ is modelled as an independent-increment non-stationary Gamma process:

$$X(t) \sim \mathrm{Gamma}\big(\alpha(t) = a t^b,\; \lambda\big), \qquad P_f(t) = P\big(X(t) \ge \rho_{\text{crit}}\big)$$

Given preventive intervention cost $C_p$ and failure consequence cost $C_f$, the renewal-theory expected life-cycle cost rate for an age-based preventive interval $T_p$ is minimized over $T_p$:

$$E[C(T_p)] = \frac{C_p R(T_p) + C_f \big(1 - R(T_p)\big)}{\int_0^{T_p} R(u)\,du}$$

## Results

### Stochastic Capacity-Loss Paths & Time-Dependent Reliability
![Gamma Deterioration and Time-Dependent Reliability](results/gamma_deterioration_and_reliability.png)

### Renewal-Based Life-Cycle Maintenance Optimization
![Life-Cycle Cost Optimization](results/lifecycle_cost_optimization.png)

## Quick Start

```bash
pip install -r requirements.txt
python gamma_reliability.py
python run_study.py
pytest -v
```

### Python Usage

```python
from gamma_reliability import GammaProcessConfig, analytical_reliability, optimize_preventive_interval
import numpy as np

cfg = GammaProcessConfig(a=0.032, b=1.30, lam=15.0, threshold=0.30, horizon_yr=50.0)
rel = analytical_reliability(cfg, np.array([10.0, 25.0, 50.0]))
opt = optimize_preventive_interval(cfg, cost_preventive=1.0, cost_failure=10.0)
print(f"50-yr Pf={rel['pf_analytical'][-1]:.3f} | Optimal Tp*={opt['optimal_tp_yr']:.1f} yr")
```

## References

1. van Noortwijk, J. M. (2009). *A survey of the application of gamma processes in maintenance*. Reliability Engineering & System Safety, 94(1), 2–21.
2. Pandey, M. D., Yuan, X.-X., & van Noortwijk, J. M. (2009). *The influence of temporal uncertainty of deterioration on life-cycle management of structures*. Structure and Infrastructure Engineering, 5(2), 145–156.
