from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import binom
from run import cases, wave, ROOT

dest=ROOT/'summaries';dest.mkdir(exist_ok=True)
raw=pd.concat([pd.read_csv(f) for f in sorted((ROOT/'records').glob('case_*.csv'))],ignore_index=True)
assert len(list((ROOT/'records').glob('case_*.csv')))==len(list(cases())) and not list((ROOT/'records').glob('FAIL*'))
assert len(raw)==1740 and np.isfinite(raw[['m','grid','tmin','norm']]).all().all()
assert np.max(np.abs(raw.norm-.2*raw['T']**(-raw.rho)))<1e-14
assert (raw.m<=raw.grid+1e-14).all()
def record(name,rows):
    df=pd.DataFrame(rows);df.to_csv(dest/(name+'.csv'),index=False);return df

def stats(pair):
    a,b=pair.iloc[:,0],pair.iloc[:,1]
    ratios=(b/a).sort_values();n=len(ratios)
    k=max(k for k in range(1,n//2+1) if 1-2*binom.cdf(k-1,n,.5)>=.95)
    return dict(n=n,H=a.median(),D=b.median(),H25=a.quantile(.25),H75=a.quantile(.75),
                D25=b.quantile(.25),D75=b.quantile(.75),ratio=ratios.median(),wins=(b<a).sum(),
                ties=(b==a).sum(),lo=ratios.iloc[k-1],hi=ratios.iloc[-k])

def pairs(df):return df.pivot(index='seed',columns='beta',values='m').sort_index(axis=1)
A=record('A',[dict(obj=o,ch=c,wave=w,**stats(pairs(f))) for (o,c,w),f in raw[raw.group=='A'].groupby(['obj','ch','wave'])])
C=[]
for (o,c),f in raw[raw.group=='C'].groupby(['obj','ch']):
    reference=pairs(f[(f.rtol==1e-12)&(f.spacing==.0625)])
    for (tol,dx),ff in f.groupby(['rtol','spacing']):
        pp=pairs(ff);gg=ff.pivot(index='seed',columns='beta',values='grid')
        C.append(dict(obj=o,ch=c,rtol=tol,dx=dx,**stats(pp),max_pair_shift=np.max(abs(pp-reference).values),
            gap=pp.iloc[:,0].median()-pp.iloc[:,1].median(),gridH=gg.iloc[:,0].median(),gridD=gg.iloc[:,1].median(),
            gridwins=(gg.iloc[:,1]<gg.iloc[:,0]).sum(),flips=((pp.iloc[:,1]<pp.iloc[:,0])!=(reference.iloc[:,1]<reference.iloc[:,0])).sum()))
C=record('C',C)
D=record('D',[dict(ch=c,beta=b,m=f.m.median())
    for (c,b),f in raw[raw.group=='D'].groupby(['ch','beta'])])

R=ROOT.parent
G=[];original=[]
for o,val,testpath in [('R',R/'rastrigin20/validation93.csv.gz',R/'rastrigin20/confirmation.csv'),('C',R/'coupled20/friction_check/budget93_validation.csv',None)]:
    data=pd.read_csv(val);sets=[set(f.gamma) for _,f in data.groupby(['channel','method'])]
    common=set.intersection(*sets)
    test=pd.read_csv(testpath) if testpath else pd.concat([pd.read_csv(R/'coupled20/friction_check'/n) for n in ['budget93_F.csv','budget93_G.csv']])
    for c in ['F','R']:
        selected=[]
        for method in ['HB','DIN']:
            f=data[(data.channel==c)&(data.method==method)&data.gamma.isin(common)].groupby('gamma').minimum.median().sort_index()
            j=f.argmin();gm=f.index[j];selected.append(gm)
            near=f[f<=1.1*f.min()]
            G.append(dict(obj=o,ch=c,method=method,n=len(common),gamma=gm,low=near.index.min(),high=near.index.max(),
                width=near.index.max()-near.index.min(),count=len(near),below=f.iloc[j-1]/f.min(),above=f.iloc[j+1]/f.min()))
        tp=test[(test.phase=='test')&(test.channel==c)]
        pp=[tp[(tp.method==m)&np.isclose(tp.gamma,g,rtol=0,atol=1e-12)].set_index('seed').minimum for m,g in zip(['HB','DIN'],selected)]
        archived=pd.concat(pp,axis=1).sort_index()
        tight=raw[(raw.group=='C')&(raw.obj==o)&(raw.ch==c)&(raw.rtol==1e-12)&(raw.spacing==.0625)]
        reference=pairs(tight).sort_index()
        assert archived.index.equals(reference.index)
        assert np.array_equal(archived.iloc[:,1]<archived.iloc[:,0],reference.iloc[:,1]<reference.iloc[:,0])
        original.append(dict(obj=o,ch=c,**stats(archived)))
record('gamma',G);record('original',original)

# Actual full-half-line force of the stopped, integer-period loop in the lower proof.
p=1.5;nu=1;rho=0.;s=12/23;b=14/69
def accel(v):
    chi=10*v**3-15*v**4+6*v**5;u=2*np.pi*chi
    du=2*np.pi*30*v**2*(1-v)**2;ddu=2*np.pi*60*v*(1-v)*(1-2*v)
    return np.array([np.cos(u),-np.sin(u)])*du**2+np.array([np.sin(u),np.cos(u)])*(ddu+du)
J=quad(lambda v:np.linalg.norm(accel(v))**p,0,1,epsabs=1e-10)[0]
loop=[]
for k in range(8,21):
    t=2**k;om=t**(-b);N=int(np.ceil(om*t));tau=N/om
    radius=.2/(om**2*(tau*J)**(1/p));grad=.1*radius**2
    norm=(tau*quad(lambda v:np.linalg.norm(radius*om**2*accel(v))**p,0,1,epsabs=1e-24)[0])**(1/p)
    loop.append(dict(k=k,T=t,gamma=om,radius=radius,cutoff=tau,grad_core=grad,norm=norm))
L=record('interior_p',loop)
print('A ratio table\n',A.pivot(index='wave',columns=['obj','ch'],values='ratio').round(3))
print('C',C.groupby(['obj','ch'])[['max_pair_shift','flips']].max())
print('D\n',D.to_string(index=False));print('Grid\n',pd.DataFrame(G).to_string(index=False))
print('p slope',np.polyfit(np.log(L['T'].tail(4)),np.log(L.grad_core.tail(4)),1)[0])

from scipy.integrate import simpson
norm_rows=[]
for w in ['1','5','10','20','40','pulse','fourier']:
    grid=np.linspace(0,1,32769); y=np.array([wave(t,w) for t in grid])
    J=quad(lambda t:wave(t,w)**2,0,1,points=np.linspace(0,1,65),limit=600)[0]
    norm_rows.append((w,np.sqrt(simpson(y*y,x=grid)/J)))
pd.DataFrame(norm_rows,columns=['wave','measured_to_budget']).to_csv(dest/'norm_check.csv',index=False)
normerr=max(abs(v-1) for _,v in norm_rows)
assert normerr < 1e-10
