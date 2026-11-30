import numpy as np
import pytest
from scipy.stats import gamma
from gamma_reliability import GammaProcessConfig, analytical_reliability
from inspection_calibration import (synthetic_inspections, fit_gamma_process,
    bootstrap_parameters, exceedance_curves, constrained_maintenance)

@pytest.fixture(scope='module')
def benchmark():
    cfg=GammaProcessConfig(); t=np.arange(0.,26.,5.)
    x=synthetic_inspections(cfg,t,n_assets=40)
    return cfg,t,x,fit_gamma_process(t,x)

def test_simulated_paths(benchmark):
    cfg,t,x,_=benchmark
    assert x.shape==(40,6)
    assert np.all(x[:,0]==0)
    assert np.all(np.diff(x,axis=1)>0)
    np.testing.assert_array_equal(x,synthetic_inspections(cfg,t))

def test_mle_recovers_process_in_large_sample():
    cfg=GammaProcessConfig(); t=np.arange(0.,26.,5.)
    f=fit_gamma_process(t,synthetic_inspections(cfg,t,2000,seed=21))
    np.testing.assert_allclose([f.a,f.b,f.lam],[cfg.a,cfg.b,cfg.lam],rtol=.16)

def test_unconditional_matches_original(benchmark):
    cfg,t,_,_=benchmark
    p=exceedance_curves([cfg.a,cfg.b,cfg.lam],t,cfg.threshold)[0]
    np.testing.assert_allclose(p,analytical_reliability(cfg,t)['pf_analytical'],rtol=1e-12)

def test_conditional_independent_increment(benchmark):
    cfg,*_=benchmark
    t=np.array([20.,30.,40.]); p=[cfg.a,cfg.b,cfg.lam]
    y=exceedance_curves(p,t,.3,20.,.1)[0]
    assert y[0]==0
    np.testing.assert_allclose(y[1:],gamma.sf(.2*cfg.lam,cfg.a*(t[1:]**cfg.b-20**cfg.b)))
    assert np.all(exceedance_curves(p,t,.3,20.,.3)==1)

def test_bootstrap_reproducibility(benchmark):
    _,t,x,_=benchmark
    b=bootstrap_parameters(t,x,n_boot=8,seed=45)
    assert b.shape==(8,3) and np.all(b>0)
    np.testing.assert_array_equal(b,bootstrap_parameters(t,x,n_boot=8,seed=45))

def test_risk_screen_feasibility(benchmark):
    _,_,_,fit=benchmark
    p=np.array([[fit.a,fit.b,fit.lam],[fit.a*1.2,fit.b,fit.lam]])
    grid=np.arange(1.,50.1,.5)
    o=constrained_maintenance(fit,p,grid,target=.025)
    i=o['screened_index']; j=o['point_index']
    assert i is not None and j is not None and i<=j
    assert o['upper_risk'][i]<=.025
    assert o['cost_rates'][i]==min(o['cost_rates'][o['upper_risk']<=.025])
    assert constrained_maintenance(fit,p,[40.,50.],target=.025)['screened_index'] is None

def test_invalid_observations(benchmark):
    _,t,x,_=benchmark
    y=x.copy(); y[0,1]=0
    with pytest.raises(ValueError): fit_gamma_process(t,y)
    with pytest.raises(ValueError): exceedance_curves([1,1,1],[1],.3,2,.1)
