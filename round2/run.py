"""Recompute the waveform, precision and damping experiments (Python 3.8+, SciPy 1.10+)."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import sys, json, itertools, csv, argparse, traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import quad
from scipy.integrate import DOP853
from pulse import ON, OFF, local_coordinates, best_in_window

ROOT=Path(__file__).resolve().parent
D=100
direction=np.cos(np.arange(1,D+1));direction/=np.linalg.norm(direction)
fourier=np.random.default_rng(70219)
amplitudes=fourier.normal(size=4);phases=fourier.uniform(0,2*np.pi,4)
frequencies=np.array([2,7,13,29])

def wave(x,name):
    if x<=0 or x>=1:return 0.
    if name=='pulse':
        v=(x-.6)/.15
        return 0. if abs(v)>=1 else np.sin(np.pi*x)**2*np.exp(1-1/(1-v*v))
    if name=='fourier':
        carrier=amplitudes@np.sin(2*np.pi*frequencies*x+phases)
    else:carrier=np.sin(2*np.pi*int(name)*x)
    return np.sin(np.pi*x)**2*carrier

def cases():
    fixed={('R','F'):(.525,.42),('R','R'):(.525,.415),
           ('C','F'):(.342919921875,.28359375),('C','R'):(.344091796875,.279541015625)}
    for (obj,ch),(hb,din) in fixed.items():
        for w,(beta,g) in itertools.product(('1','5','10','20','40','pulse','fourier'),((0,hb),(.4,din))):
            yield ('A',obj,ch,w,256,0,beta,g,2400,10,1e-10,'tuned')
        for s,(beta,g),tol in itertools.product(([1400] if obj=='R' else [1700,1800]),((0,hb),(.4,din)),(1e-8,1e-10,1e-12)):
            yield ('C',obj,ch,'20',256,0,beta,g,s,10,tol,'precision')
    for ch,beta in itertools.product('FR',(0,.1,.2,.4,.8)):
        yield ('D','C',ch,'20',256,0,beta,.3,2400,10,1e-10,'common')

def solve(case, fresh=False):
    group,obj,ch,w,T,rho,beta,g,seed,n,rtol,rule=case
    basename='_'.join(map(str,case))
    out=ROOT/'records'/('case_'+basename+'.csv')
    if not fresh and out.exists():return
    def grad(x):
        return ((2*x+20*np.pi*np.sin(2*np.pi*x))/(2+40*np.pi**2) if obj=='R' else
                .4*np.sin(x)+x.mean(axis=-1,keepdims=True)-.03)
    target=.2*T**(-rho)
    J=quad(lambda x:wave(x,w)**2,0,1,points=np.linspace(0,1,65),limit=600,epsabs=1e-14)[0]
    mult=target/np.sqrt(T*J)
    x0=np.array([np.random.default_rng(j).uniform(-3,3,D) for j in range(seed,seed+n)])
    pulsed = w == 'pulse'
    start, gradient, setup_calls = x0, grad, 0
    if pulsed:
        start, gradient, setup_calls = local_coordinates(obj,x0,grad,beta,g,T)
    def field(t,flat):
        x,z,v=flat.reshape(3,n,D);u=mult*wave(t/T,w)*direction
        reported=gradient(x)+(u if ch=='R' else 0)
        return np.stack([z-beta*reported,-g*z-(1-beta*g)*reported+(u if ch=='F' else 0),
                         g*(x-v) if pulsed else g*(x-x0-v)]).ravel()
    initial=np.stack([start,beta*gradient(start),np.zeros_like(x0)]).ravel()
    # Keep the absolute tolerance below the pre-pulse displacements.
    atol=rtol*1e-20 if pulsed else rtol/100
    max_step = (.5 if rtol>1e-11 else .25) if pulsed else min(4,T/(4*int(w)) if w.isdigit() else T/160)
    solver=DOP853(field,0.,initial,float(T),rtol=rtol,atol=atol,max_step=max_step)
    breaks=[0.];starts=[];coef=[]
    while solver.status=='running':
        solver.step()
        if solver.status=='failed':raise RuntimeError('DOP853 failed at '+str(solver.t))
        seg=solver.dense_output()
        starts.append(seg.y_old.reshape(3,n,D)[2].copy())
        coef.append(seg.F.reshape(7,3,n,D)[:,2].copy())
        breaks.append(solver.t)
    starts=np.array(starts);coef=np.array(coef);breaks=np.array(breaks)
    def norm(t,idx):
        j=np.clip(np.searchsorted(breaks,t,side='right')-1,0,len(starts)-1)
        y=(t-breaks[j])/(breaks[j+1]-breaks[j]);y=y[:,None]
        v=np.zeros((len(j),D))
        for k in range(6,-1,-1):
            v+=coef[j,k,idx];v*=y if k%2==0 else 1-y
        h=-np.expm1(-g*t)
        mean=(v+starts[j,idx])/np.where(h,h,1.)[:,None]
        if pulsed:
            mean[h==0]=start[idx]
            return np.linalg.norm(gradient(mean,idx),axis=-1)
        return np.linalg.norm(grad(x0[idx]+mean),axis=-1)
    records=[]
    spacings = {'C': (.25, .125, .0625), 'check': (.0625,)}
    for dx in spacings.get(group, (.25,)):
        ts=np.arange(0,T+dx/2,dx)
        for i in range(n):
            v=np.concatenate([norm(t,i) for t in np.array_split(ts,max(1,len(ts)//800))])
            mid=np.where((v[1:-1]<=v[:-2])&(v[1:-1]<v[2:]))[0]+1
            # Even if the lowest grid value is an endpoint, search its adjacent cell.
            mid=np.unique(np.r_[0,mid,len(ts)-1]);left=ts[np.maximum(0,mid-1)];right=ts[np.minimum(len(ts)-1,mid+1)]
            golden=(np.sqrt(5)-1)/2
            for _ in range(52):
                a=right-golden*(right-left);b=left+golden*(right-left)
                keep=norm(a,i)<=norm(b,i);left,right=np.where(keep,left,a),np.where(keep,b,right)
            tt=np.r_[0,(left+right)/2,T,ts[v.argmin()]]
            vv=norm(tt,i);k=vv.argmin()
            row=dict(group=group,obj=obj,ch=ch,wave=w,T=T,rho=rho,beta=beta,gamma=g,seed=seed+i,
                rtol=rtol,atol=atol,spacing=dx,rule=rule,norm=mult*np.sqrt(T*J),m=vv[k],
                grid=v.min(),tmin=tt[k],steps=solver.nfev,accepted=len(breaks)-1)
            if group in ('A','check'):
                row['end_m'] = norm(np.array([float(T)]),i)[0]
            if pulsed:
                row.update(setup_nfev=setup_calls, onset=ON*T, withdrawal=OFF*T,
                           m_onset=norm(np.array([ON*T]),i)[0])
                raw_t,raw_m=row['tmin'],row['m']
                for label,lo,hi in [('pre',0.,ON*T),('active',ON*T,OFF*T),('post',OFF*T,T)]:
                    m,t=best_in_window(norm,i,lo,hi,dx if rtol>1e-11 else dx/2)
                    # Retain a better result from the original whole-interval search.
                    # On an exact tie use the same sample time in both records.
                    if lo<=raw_t<=hi and raw_m<=m:
                        m,t=raw_m,raw_t
                    row['m_'+label],row['t_'+label]=m,t
                    if m < row['m']:
                        row.update(m=m,tmin=t)
            records.append(row)
    with out.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    out.with_suffix('.tmp').replace(out)

def execute(job):
    case, fresh = job
    try:solve(case, fresh)
    except Exception:
        (ROOT/'records'/('FAIL_'+'_'.join(map(str,case))+'.txt')).write_text(traceback.format_exc())
        raise

if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--workers',type=int,default=4)
    arg.add_argument('--groups',default='ACD');arg.add_argument('--fresh',action='store_true',help='Recompute even when archived outputs exist');o=arg.parse_args()
    (ROOT/'records').mkdir(exist_ok=True)
    jobs=[q for q in cases() if q[0] in o.groups]
    jobs.sort(key=lambda x:('DCA'.index(x[0]),x[4]))
    print('Batched scenarios',len(jobs),flush=True)
    with ProcessPoolExecutor(o.workers) as ex:
        for k,_ in enumerate(ex.map(execute,((case,o.fresh) for case in jobs)),1):
            if k%10==0:print(k,'/',len(jobs),flush=True)
