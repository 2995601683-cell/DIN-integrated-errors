"""Regenerate tabular summaries, exact theory curves, and figures from the numerical records."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'experiments'))
import discrete_comparison as dc
out=here/'independent_results'
hard=json.loads((here/'experiments/additions/complexity_20261030/results/hard_results.json').read_text())
hard=pd.DataFrame(hard['rows'])
raw=hard[hard.kind.isin(['loop','platform'])].pivot(index=['rho','schedule','T'],columns='kind',values='m_grid').reset_index()
raw['maximum']=raw[['loop','platform']].max(axis=1)
raw['relative']=raw.maximum/raw.groupby(['rho','schedule']).maximum.transform('first')
raw.to_csv(out/'hard_residuals.csv',index=False)
fit=[]
for (rho,rule),g in raw.groupby(['rho','schedule']):
    for k in [15,17]:
        a=g[g['T']>=2**k];x=np.log(a['T']); y=np.log(a.maximum); b,c=np.polyfit(x,y,1)
        fit.append([rho,rule,k,20,-b,1-np.square(y-(b*x+c)).sum()/np.square(y-y.mean()).sum()])
pd.DataFrame(fit,columns=['rho','schedule','k_start','k_end','decay_exponent','R_squared']).to_csv(out/'tail_fits.csv',index=False)
discrete=[]
for dim,(step,_,__,cap) in dc.CASES.items():
    for method in dc.METHODS:
        _,__,metrics=dc.run(dim,step,cap,method)
        for eps in [1e-3,1e-5,1e-8,1e-10]:
            for col,key in [(2,'current'),(3,'averaged')]:
                hits=np.flatnonzero(metrics[:,col]<=eps)
                discrete.append([dim,method,step,cap,eps,key,int(hits[0]) if hits.size else '>K',2*(int(hits[0])+1) if hits.size else 2*(cap+1)])
pd.DataFrame(discrete,columns=['dim','method','step','cap','eps','gradient_at','first_k','gradient_calls_with_monitoring']).to_csv(out/'discrete_costs.csv',index=False)
plt.rcParams.update({'font.family':"STIXGeneral",'mathtext.fontset':'stix','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.65})
colors=['#386d45','#b45424','#00688d']
fig,ax=plt.subplots(figsize=(3.35,2.12))
ax.axhline(1.75,color='.45',ls='--',lw=1)
phase=[]
for i,(p,txt) in enumerate([(1,'1'),(1.5,'3/2'),(2,'2')]):
    rc=(1-1/p)/7
    x=np.unique(np.r_[np.linspace(0,.15,301),rc])
    y=np.maximum(1.75,(9-2/p)/(4*(1+2*x)))
    phase.extend(zip([p]*len(x),x,y))
    ax.plot(x,y,color=colors[i],lw=1.0,ls=[':','-.','--'][i],label='$p='+txt+'$')
    ax.plot(rc,1.75,marker=['o','s','D'][i],ms=4,mfc='white',color=colors[i],clip_on=False,zorder=5)
ax.set(xlabel=r'Budget exponent $\rho$',ylabel=r'Time exponent $q$',xlim=(-.004,.153),ylim=(1.73,2.015),yticks=[1.75,1.85,2],xticks=[0,.05,.10,.15])
ax.legend(frameon=False,loc='upper right',handlelength=2)
fig.tight_layout(pad=.45);fig.savefig(out/'phase.pdf');plt.close(fig)
pd.DataFrame(phase,columns=['p','rho','q']).to_csv(out/'phase.csv',index=False)
