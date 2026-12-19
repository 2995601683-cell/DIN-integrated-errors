"""Independent replay of the 100-dimensional 20-cycle comparison in physical (position, velocity) coordinates.
Two exponential means on each trajectory isolate dynamics and readout changes.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,itertools,sys,time
from scipy.integrate import DOP853,simpson
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from input_budget import line_amplitude
D=100
d=np.cos(np.arange(1,D+1));d/=np.linalg.norm(d)
def run(args):
    obj,ch,T,n,rho,j,rule=args
    gb,ga={('R','F'):(.525,.42),('R','R'):(.525,.415),('C','F'):(.342919921875,.28359375),('C','R'):(.344091796875,.279541015625)}[obj,ch]; gs=[gb,ga]
    g=gs[rule]; beta=.4 if rule==1 else 0.
    def grad(x):return ((2*x+20*np.pi*np.sin(2*np.pi*x))/(2+40*np.pi**2) if obj=='R' else .4*np.sin(x)+x.mean(axis=-1,keepdims=True)-.03)
    def hessv(x,v):return ((2+40*np.pi**2*np.cos(2*np.pi*x))/(2+40*np.pi**2)*v if obj=='R' else .4*np.cos(x)*v+v.mean())
    x0=np.random.default_rng(j).uniform(-3,3,D)
    amp=line_amplitude(n,T,.2*T**(-rho))
    fr=2*np.pi*n/T
    def field(t,flat):
        x,v,yb,ya=flat.reshape(4,D)
        w=np.sin(np.pi*t/T)**2
        u=amp*w*np.sin(fr*t)
        up=amp*(np.pi/T*np.sin(2*np.pi*t/T)*np.sin(fr*t)+w*fr*np.cos(fr*t))
        accel=-g*v-beta*hessv(x,v)-grad(x)+(u if ch=='F' else -u-beta*up)*d
        return np.stack([v,accel,gb*(x-yb),ga*(x-ya)]).ravel()
    ivp=DOP853(field,0.,np.stack([x0,np.zeros(D),x0,x0]).ravel(),float(T),rtol=2e-12,atol=2e-14,max_step=min(1.0,T/(12*n)))
    breaks=[0.];coef=[];base=[]
    while ivp.status=='running':
        ivp.step();assert ivp.status!='failed'
        seg=ivp.dense_output()
        breaks.append(ivp.t);coef.append(seg.F.reshape(7,4,D)[:,[0,2,3]].copy());base.append(seg.y_old.reshape(4,D)[[0,2,3]].copy())
    breaks=np.array(breaks);coef=np.array(coef);base=np.array(base)
    def val(ts,k):
        ix=np.clip(np.searchsorted(breaks,ts,side='right')-1,0,len(base)-1)
        z=((ts-breaks[ix])/(breaks[ix+1]-breaks[ix]))[:,None];y=np.zeros((len(ix),D))
        for l in range(6,-1,-1):
            y+=coef[ix,l,k];y*= z if l%2==0 else 1-z
        y+=base[ix,k]
        if k:
            h=-np.expm1(-gs[k-1]*ts)[:,None]; y=x0+(y-x0)/np.where(h,h,1.)
        return np.linalg.norm(grad(y),axis=1)
    rows=[]
    step=.125; ts=np.arange(0,T+step/2,step)
    for k,meas in enumerate(['instant','HB','DIN']):
        m=np.concatenate([val(arr,k) for arr in np.array_split(ts,1+len(ts)//500)])
        mid=np.r_[0,np.where((m[1:-1]<=m[:-2])&(m[1:-1]<m[2:]))[0]+1,len(ts)-1];l=ts[np.maximum(0,mid-1)];r=ts[np.minimum(mid+1,len(ts)-1)]
        for _ in range(51):
            a=r-.618033988749895*(r-l);b=l+.618033988749895*(r-l);keep=val(a,k)<=val(b,k)
            l,r=np.where(keep,l,a),np.where(keep,b,r)
        tt=np.r_[0.,(l+r)*.5,T,ts[m.argmin()]];z=val(tt,k);idx=z.argmin()
        rows.append((obj,ch,T,n,rho,j,['HB','DIN'][rule],meas,g,(gs[k-1] if k else 0.),z[idx],tt[idx],m[-1],np.sqrt((m[ts>=T/2]**2).mean()),m.min()))
    return rows

if __name__=='__main__':
    jobs=[(o,c,256,20,0,j,k) for o in 'CR' for c in 'FR' for j in (list(range(1700,1710))+list(range(1800,1810)) if o=='C' else range(1400,1410)) for k in (0,1)]
    with ProcessPoolExecutor(int(os.environ.get('DIN_WORKERS','4'))) as pool:ans=[r for result in pool.map(run,jobs) for r in result]
    df=pd.DataFrame(ans,columns='obj ch T n rho seed dyn out gamma rate m tmin end rms_half grid'.split())
    df.to_csv(ROOT/'crossmean_raw.csv',index=False)
    keys=['obj','ch','seed']
    h=df.pivot(index=keys,columns=['dyn','out'],values='m')
    res=pd.DataFrame(dict(original=h['DIN','DIN']/h['HB','HB'],both_HB=h['DIN','HB']/h['HB','HB'],both_DIN=h['DIN','DIN']/h['HB','DIN'],instant=h['DIN','instant']/h['HB','instant']))
    res.to_csv(ROOT/'crossmean.csv');print(res.groupby(level=[0,1]).median())
