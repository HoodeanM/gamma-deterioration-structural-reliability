"""Generate reproducible synthetic-inspection benchmark figures and CSV outputs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gamma
from gamma_reliability import GammaProcessConfig
from inspection_calibration import (synthetic_inspections,fit_gamma_process,
    bootstrap_parameters,exceedance_curves,constrained_maintenance)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'


def main():
    OUT.mkdir(exist_ok=True)
    cfg=GammaProcessConfig()
    t=np.arange(0.,26.,5.)
    x=synthetic_inspections(cfg,t,n_assets=40)
    fit=fit_gamma_process(t,x)
    p=np.array([fit.a,fit.b,fit.lam])
    boot=bootstrap_parameters(t,x,n_boot=200)
    ci=np.quantile(boot,[.025,.975],axis=0)
    ages=np.linspace(0.,50.,251)
    point=exceedance_curves(p,ages,cfg.threshold)[0]
    low,high=np.quantile(exceedance_curves(boot,ages,cfg.threshold),[.025,.975],axis=0)
    truth=exceedance_curves([cfg.a,cfg.b,cfg.lam],ages,cfg.threshold)[0]
    grid=np.arange(1.,50.01,.25)
    opt=constrained_maintenance(fit,boot,grid,target=.025,threshold=cfg.threshold)
    with (OUT/'synthetic_inspections.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['asset_id','age_years','deterioration'])
        w.writerows((i+1,age,value) for i,row in enumerate(x) for age,value in zip(t,row))
    np.savetxt(OUT/'bootstrap_parameters.csv',boot,delimiter=',',header='a,b,lambda',comments='')
    with (OUT/'inspection_study_summary.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['parameter','generating_value','MLE','bootstrap_2.5pct','bootstrap_97.5pct'])
        w.writerows(zip(['a','b','lambda'],[cfg.a,cfg.b,cfg.lam],p,ci[0],ci[1]))
        w.writerow(['successful_bootstraps',200,len(boot),'',''])
        for key,idx in [('unconstrained',int(np.argmin(opt['cost_rates']))),('pointwise_constraint',opt['point_index']),('bootstrap_screen',opt['screened_index'])]:
            w.writerow([key,'',grid[idx] if idx is not None else 'infeasible','',''])
    np.savetxt(OUT/'maintenance_tradeoff.csv', np.column_stack([grid,opt['cost_rates'],opt['point_risk'],opt['upper_risk']]),delimiter=',',header='interval_years,cost_rate,point_risk,bootstrap_95pct_risk',comments='')
    # A two-panel scientific figure, explicitly marking forecast extrapolation.
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    blue='#204E78'; teal='#187E78'; orange='#C47931'; grey='#56636F'
    fig,ax=plt.subplots(1,2,figsize=(12,5.1),layout='constrained')
    for row in x: ax[0].plot(t,row,color=blue,alpha=.16,lw=.9,marker='o',ms=2)
    ax[0].plot(t,x.mean(axis=0),color=blue,lw=2.4,marker='o',label='Observed sample mean')
    ax[0].plot(ages,fit.a*ages**fit.b/fit.lam,color=teal,lw=2.3,label='Fitted process mean')
    ax[0].axvspan(25,50,color=grey,alpha=.07,label='Forecast beyond inspections'); ax[0].axvline(25,color=grey,ls=':',lw=1)
    ax[0].axhline(cfg.threshold,color=orange,ls='--',label='Deterioration threshold')
    ax[0].set(xlabel='Asset age (years)',ylabel='Deterioration variable',title='A  |  Synthetic inspection histories',xlim=(0,50),ylim=(0,None))
    ax[0].legend(loc='upper left',fontsize=9,frameon=False)
    ax[1].axvspan(25,50,color=grey,alpha=.07)
    ax[1].fill_between(ages,low,high,color=teal,alpha=.2,label='95% pointwise bootstrap interval')
    ax[1].plot(ages,point,color=teal,lw=2.5,label='Fitted exceedance probability')
    ax[1].plot(ages,truth,color=grey,ls='--',lw=1.6,label='Generating model (known)')
    ax[1].axvline(25,color=grey,ls=':',lw=1)
    ax[1].set(xlabel='Asset age (years)',ylabel='Threshold-exceedance probability',title='B  |  Reliability forecast',xlim=(0,50),ylim=(0,1))
    ax[1].legend(loc='upper left',fontsize=9,frameon=False)
    for a in ax:a.grid(alpha=.16);a.set_axisbelow(True)
    fig.suptitle(f'From inspection histories to time-dependent reliability\n40 synthetic assets • 5-year inspections • {len(boot)} successful bootstrap fits',fontsize=15,fontweight='bold')
    fig.savefig(OUT/'inspection_calibration_and_reliability.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4.9),layout='constrained')
    ax[0].plot(grid,opt['point_risk'],color=blue,lw=2.2,label='Fitted probability')
    ax[0].plot(grid,opt['upper_risk'],color=orange,lw=2.2,label='95th bootstrap percentile')
    ax[0].axhline(opt['target'],ls='--',color=grey,label='Illustrative 2.5% cycle limit')
    ax[0].fill_between(grid,0,1,where=opt['upper_risk']<=opt['target'],color=teal,alpha=.1,label='Passes uncertainty screen')
    ax[0].set(xlabel='Preventive interval (years)',ylabel='Cycle threshold-exceedance probability',title='A  |  Uncertainty-aware risk screen',ylim=(0,1))
    ax[0].legend(loc='upper left',fontsize=9,frameon=False)
    ax[1].plot(grid,opt['cost_rates'],color=blue,lw=2.2,label='Expected renewal cost rate')
    ax[1].set(xlabel='Preventive interval (years)',ylabel='Cost rate ($C_p$/year)',title='B  |  Cost versus risk trade-off',xlim=(5,50),ylim=(0,1.08*np.max(opt['cost_rates'][grid>=5])))
    for label,idx,c in [('Cost-only optimum',int(np.argmin(opt['cost_rates'])),blue),('Fitted-risk optimum',opt['point_index'],teal),('Risk-screened optimum',opt['screened_index'],orange)]:
        if idx is not None:
            ax[1].scatter(grid[idx],opt['cost_rates'][idx],s=64,color=c,zorder=4)
            ax[1].axvline(grid[idx],ls=':',color=c,label=f'{label}: {grid[idx]:g} yr')
    ax[1].legend(loc='upper right',fontsize=9,frameon=False)
    for a in ax:a.grid(alpha=.16);a.set_axisbelow(True)
    fig.suptitle('Risk-informed preventive maintenance optimisation\nSynthetic benchmark • failure/prevention cost ratio = 10 • cost plot shows ages 5–50 yr',fontsize=15,fontweight='bold')
    fig.savefig(OUT/'risk_constrained_maintenance.png',dpi=220);plt.close(fig)
    print('MLE:',p,'\n95% intervals:',ci,'\nBootstrap successes:',len(boot))
    print('50-year fitted risk:',point[-1], 'interval:',low[-1],high[-1])
    print('Optima:',opt['optimal_tp_yr'],grid[opt['point_index']],grid[opt['screened_index']])
    print('Decision costs and risk:')
    for idx in (int(np.argmin(opt['cost_rates'])),opt['point_index'],opt['screened_index']):
        print(grid[idx],opt['cost_rates'][idx],opt['point_risk'][idx],opt['upper_risk'][idx])

if __name__=='__main__': main()
