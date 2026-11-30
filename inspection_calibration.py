"""Synthetic inspection-data calibration of a shared gamma deterioration process.

All observations are simulated, exact and uncensored. Independent assets share
one parameter vector. Bootstrap intervals quantify sampling uncertainty under
this model; they do not cover model discrepancy or field measurement error.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import gamma
from gamma_reliability import GammaProcessConfig, optimize_preventive_interval


@dataclass(frozen=True)
class FitResult:
    a: float
    b: float
    lam: float
    negative_log_likelihood: float

    def config(self, **kwargs) -> GammaProcessConfig:
        return GammaProcessConfig(a=self.a, b=self.b, lam=self.lam, **kwargs)


def _validate_times(times):
    t = np.asarray(times, dtype=float)
    if (t.ndim != 1 or len(t) < 3 or t[0] != 0 or
            not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)):
        raise ValueError('Inspection times must start at zero and increase strictly.')
    return t


def synthetic_inspections(cfg, times, n_assets=40, seed=2026):
    """Generate exact cumulative deterioration at scheduled inspections."""
    t = _validate_times(times)
    if isinstance(n_assets, bool) or not isinstance(n_assets, (int, np.integer)) or n_assets < 2:
        raise ValueError('At least two independent assets are required.')
    rng = np.random.default_rng(seed)
    increments = rng.gamma(cfg.a * np.diff(t**cfg.b), 1/cfg.lam,
                           size=(n_assets, len(t)-1))
    return np.column_stack((np.zeros(n_assets), np.cumsum(increments, axis=1)))


def fit_gamma_process(times, observations):
    """Fit positive a, b, lambda by independent-increment maximum likelihood.

    The optimisation uses log parameters and time normalised by 10 years.
    Broad finite bounds are numerical safeguards; boundary fits are rejected.
    """
    t = _validate_times(times)
    x = np.asarray(observations, dtype=float)
    if (x.ndim != 2 or x.shape[1] != len(t) or x.shape[0] < 2 or
            not np.all(np.isfinite(x)) or np.any(x[:, 0] != 0)):
        raise ValueError('Observations must contain at least two finite paths starting at zero.')
    dx = np.diff(x, axis=1)
    if np.any(dx <= 0):
        raise ValueError('Exact increments must be positive; rounded or censored data need a different likelihood.')
    log_sum = np.log(dx).sum(axis=0)
    sum_dx = dx.sum(axis=0)
    n = x.shape[0]
    s = t/10.0
    bounds = [(-10., 7.), (-3., 2.), (-5., 12.)]

    def objective(z):
        A, b, rate = np.exp(z)
        k = A*np.diff(s**b)
        return float(-np.sum(n*(k*np.log(rate)-gammaln(k)) + (k-1)*log_sum-rate*sum_dx))

    candidates = [minimize(objective, np.log([A, b, rate]), method='L-BFGS-B',
                           bounds=bounds, options={'ftol': 1e-12, 'gtol': 1e-6})
                  for A,b,rate in [(0.6,1.,15.), (1.2,1.5,25.), (0.3,0.7,8.)]]
    good = [r for r in candidates if r.success and np.isfinite(r.fun)
            and all(lo+1e-5 < v < hi-1e-5 for v,(lo,hi) in zip(r.x,bounds))]
    if not good:
        raise RuntimeError('Gamma likelihood optimisation failed or reached a parameter boundary.')
    best = min(good, key=lambda r:r.fun)
    A,b,rate = np.exp(best.x)
    return FitResult(float(A/10.**b),float(b),float(rate),float(best.fun))


def bootstrap_parameters(times, observations, n_boot=200, seed=2027):
    """Resample whole asset histories, preserving within-asset inspection structure."""
    x = np.asarray(observations, dtype=float)
    fit_gamma_process(times, x)  # validate data even if no replicate converges
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int,np.integer)) or n_boot < 2:
        raise ValueError('At least two bootstrap replicates are required.')
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        try:
            fit = fit_gamma_process(times, x[rng.integers(len(x),size=len(x))])
            out.append([fit.a,fit.b,fit.lam])
        except RuntimeError:
            continue
    if len(out) < max(2, int(np.ceil(.95*n_boot))):
        raise RuntimeError('Too many bootstrap fits failed; investigate identifiability.')
    return np.asarray(out)


def exceedance_curves(parameters, ages, threshold, observed_age=0., observed_x=0.):
    """Threshold-exceedance curves, optionally conditional on exact inspection.

    Conditioning uses independent future increments and fixed shared parameters.
    It does not infer an asset-specific random effect or update parameter weights.
    """
    p = np.atleast_2d(np.asarray(parameters,dtype=float))
    t = np.asarray(ages,dtype=float)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.all(np.isfinite(p)) or np.any(p<=0)
            or t.ndim != 1 or not np.all(np.isfinite(t)) or np.any(t<observed_age)
            or not np.all(np.isfinite([threshold, observed_age, observed_x]))
            or threshold<=0 or observed_age<0 or observed_x<0
            or (observed_age==0 and observed_x!=0)):
        raise ValueError('Invalid parameters, prediction times or observed state.')
    if observed_x >= threshold:
        return np.ones((len(p),len(t)))
    a,b,rate = p[:,0,None],p[:,1,None],p[:,2,None]
    shape = a*(t[None,:]**b-observed_age**b)
    out = np.zeros_like(shape)
    np.copyto(out, gamma.sf((threshold-observed_x)*rate, np.where(shape>0,shape,1)), where=shape>0)
    return out


def constrained_maintenance(fit, bootstrap, grid, target=0.10, upper_quantile=0.95,
                            threshold=0.30, cost_failure=10.):
    """Minimise fitted renewal cost subject to an illustrative cycle risk limit.

    The conservative screen uses a pointwise bootstrap percentile of cumulative
    threshold-exceedance probability at the intervention age, not an annual
    failure probability or a formal code-based safety requirement.
    """
    if not 0<target<1 or not 0.5<upper_quantile<1:
        raise ValueError('Invalid probability target or uncertainty quantile.')
    grid = np.asarray(grid,dtype=float)
    if (grid.ndim != 1 or grid.size == 0 or not np.all(np.isfinite(grid))
            or np.any(grid <= 0) or np.any(np.diff(grid) <= 0)):
        raise ValueError('Candidate intervals must be finite, positive and strictly increasing.')
    cfg = fit.config(threshold=threshold, horizon_yr=float(np.max(grid)))
    base = optimize_preventive_interval(cfg,cost_failure=cost_failure,tp_grid=grid)
    point = exceedance_curves([fit.a,fit.b,fit.lam],grid,threshold)[0]
    upper = np.quantile(exceedance_curves(bootstrap,grid,threshold),upper_quantile,axis=0)
    def best(risk):
        feasible = np.flatnonzero(risk <= target)
        return None if not len(feasible) else int(feasible[np.argmin(base['cost_rates'][feasible])])
    return {**base,'point_risk':point,'upper_risk':upper,
            'point_index':best(point),'screened_index':best(upper),'target':target}
