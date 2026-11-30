# Stochastic Gamma-Process Deterioration & Time-Dependent Structural Reliability (Python)

A clean, reproducible Python benchmark modelling **monotonic structural deterioration** (such as RC bridge-column capacity loss) via a **non-stationary Gamma process**, evaluating **time-dependent threshold-exceedance probability $P_f(t)$ and reliability index $\beta(t)$**, and solving **renewal-based preventive maintenance optimisation** over a 50-year service life.

## Formulation

Cumulative structural deterioration $X(t)$ is modelled as an independent-increment non-stationary Gamma process:

$$X(t) \sim \mathrm{Gamma}\big(\alpha(t) = a t^b,\; \lambda\big), \qquad P_f(t) = P\big(X(t) \ge \rho_{\text{crit}}\big)$$

Given preventive intervention cost $C_p$ and failure consequence cost $C_f$, the renewal-theory expected life-cycle cost rate for an age-based preventive interval $T_p$ is minimised over $T_p$:

$$E[C(T_p)] = \frac{C_p R(T_p) + C_f \big(1 - R(T_p)\big)}{\int_0^{T_p} R(u)\,du}$$

## Model assumptions and limitations

- This is an illustrative, uncalibrated benchmark, not a validated model of a particular structure. The gamma process has non-negative, independent increments and a time-dependent shape function. Its rate is `lam` (scale = 1/lam).
- Failure means exceedance of a prescribed deterioration threshold, not demonstrated structural collapse. The process is unbounded; a fractional capacity-loss interpretation requires additional physical modelling. The percentage plots express the deterioration variable in percentage units, not bounded measured capacity loss.
- Renewal cycles assume instantaneous, perfect restoration, identical independent cycles and constant costs; discounting, inspection costs and imperfect repairs are excluded. The objective is a long-run expected renewal cost rate, not total discounted cost over 50 years. The horizon bounds the candidate grid, and the optimum is a grid minimum.
- At zero failure probability the reliability index is +infinity; at unit probability it is -infinity. Non-finite indices are omitted from plots. Numerically underflowed tail probabilities may also yield infinite values.

## Results

### Stochastic Deterioration Paths & Time-Dependent Reliability
![Gamma Deterioration and Time-Dependent Reliability](results/gamma_deterioration_and_reliability.png)

### Renewal-Based Life-Cycle Maintenance Optimisation
![Life-Cycle Cost Optimisation](results/lifecycle_cost_optimization.png)

## Quick Start

```bash
python -m pip install -r requirements-dev.txt
python gamma_reliability.py
python run_study.py
python -m pytest -v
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

## Extension: synthetic inspection calibration and risk-informed maintenance

This extension demonstrates how scheduled, exact deterioration observations can be used to estimate a non-stationary gamma process and propagate parameter sampling uncertainty to maintenance decisions. It is a **synthetic numerical experiment**, not an empirical validation or a design recommendation for real assets.

1. Generate 40 independent asset histories, inspected every five years from age 0 to 25, using the original illustrative parameter values.
2. Estimate the common parameters \(a,b,\lambda\) by maximising the independent gamma-increment likelihood. Each increment over \([t_i,t_{i+1}]\) has shape \(a(t_{i+1}^b-t_i^b)\) and rate \(\lambda\). Optimisation is in logarithmic parameter space with multiple starting points.
3. Resample entire asset histories 200 times and refit the model to obtain pointwise percentile bootstrap intervals for the estimated parameters and threshold-exceedance probability. The true generating curve is available for comparison because the data are synthetic.
4. Evaluate the original long-run renewal cost rate using the fitted model over intervention ages 1–50 years in 0.25-year increments. Compare an unconstrained minimum, a fitted-risk constraint, and a conservative screen using the pointwise 95th bootstrap percentile of risk. The illustrative per-cycle limit is 2.5%; it is **not** an annual failure probability, a code requirement, or a simultaneous confidence bound. The economic objective uses fitted parameters in all three cases.

### Calibration and forecast

![Synthetic inspection calibration and time-dependent reliability](results/inspection_calibration_and_reliability.png)

### Cost and risk trade-off

![Risk-informed preventive maintenance optimisation](results/risk_constrained_maintenance.png)

For the default seeded experiment, all 200 bootstrap fits succeeded. The fitted parameters are `a = 0.05472`, `b = 1.16459`, `lambda = 16.02688`. The fitted 50-year threshold-exceedance probability is 0.513, with a pointwise 95% bootstrap interval of approximately [0.335, 0.695]. The cost-only, fitted-risk and bootstrap-screened grid optima are 22.25, 17.75 and 14.00 years, respectively. These values describe only the supplied synthetic scenario.

### Reproduce the extension

```bash
python -m pip install -r requirements-dev.txt
python run_inspection_study.py
python -m pytest -v
```

- `inspection_calibration.py`: simulation, maximum likelihood estimation, asset-level bootstrap, conditional/unconditional prediction and constrained optimisation.
- `run_inspection_study.py`: seeded benchmark, figures and numerical outputs.
- `results/synthetic_inspections.csv`: exact simulated observations in long format.
- `results/bootstrap_parameters.csv`: successful bootstrap parameter estimates.
- `results/inspection_study_summary.csv` and `results/maintenance_tradeoff.csv`: fit and decision outputs.
- `tests/test_inspection_calibration.py`: tests of parameter recovery, deterministic simulation, conditional prediction, bootstrap reproducibility, feasibility and invalid-input handling.

### Additional limitations

Assets share the same parameters and have independent histories. Inspection error, rounding, censoring, missing observations, heterogeneous asset populations and maintenance-induced changes to the deterioration process are not modelled. Forecasts beyond age 25 extrapolate the fitted model; bootstrap intervals represent sampling uncertainty, not all physical or model uncertainty. The bootstrap is frequentist, not Bayesian updating. Conditional prediction (available in the module) uses independent future increments given an exactly observed state and fixed shared parameters; it does not infer individual random effects. The 2.5% threshold is selected solely to illustrate the cost–risk trade-off. No field data or experimental calibration is claimed.

## References

1. van Noortwijk, J. M. (2009). *A survey of the application of gamma processes in maintenance*. Reliability Engineering & System Safety, 94(1), 2–21.
2. Pandey, M. D., Yuan, X.-X., & van Noortwijk, J. M. (2009). *The influence of temporal uncertainty of deterioration on life-cycle management of structures*. Structure and Infrastructure Engineering, 5(2), 145–156.
