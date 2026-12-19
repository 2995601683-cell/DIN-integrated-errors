"""Run with Python 3.8+, numpy, pandas and scipy (tested with SciPy 1.10)."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from pathlib import Path
import json
import numpy as np
from scipy.integrate import DOP853
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from input_budget import carrier_energy

ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8-sig"))
KEY=["problem","wave","dim","channel","method"]
T=P["T"]
REG=2+40*np.pi**2

def problem_gradient(x,problem,weights):
    d=x.shape[-1]
    if problem=="rastrigin":
        return (2*x+20*np.pi*np.sin(2*np.pi*x))/REG
    g=.4*np.sin(x)+(x.mean(axis=-1,keepdims=True)-.3/np.sqrt(d))
    if problem=="rank_deficient":
        pair=.5*weights*(x[...,::2]-x[...,1::2])
        g[...,::2]+=pair
        g[...,1::2]-=pair
    return g

def run(task):
    problem,wave,d,channel,method,gamma,beta,phase=task[:8]
    first=task[8] if len(task)>8 else {"repeat":900,"validation":700}.get(phase,800)
    seeds=np.arange(first,first+10)
    dt=.25 if phase=="fine" else .5
    cell=dt/2
    n=len(seeds)
    x0=np.array([np.random.default_rng(int(s)).uniform(-3,3,d) for s in seeds])
    direction=np.cos(np.arange(1,d+1,dtype=float))
    direction/=np.linalg.norm(direction)
    # Q=a a^T + sum_j w_j u_j u_j^T, u_j=(e_(2j)-e_(2j+1))/sqrt(2)
    weights=np.geomspace(.1,9,d//2)
    def grad(x): return problem_gradient(x,problem,weights)
    def vector_input(t):
        envelope=np.sin(np.pi*t/T)**2
        scale=.2*envelope/np.sqrt(T*3/8)
        if wave=='osc' or wave.startswith('line'):
            cycles=5 if wave=='osc' else int(wave[4:])
            scale=scale*np.sqrt((3/8)/carrier_energy(cycles))*np.sin(2*np.pi*cycles*t/T)
        return scale[...,None]*direction
    gf=method=="GF"
    def field(y,sig):
        x,z,v=y
        g=grad(x)
        if channel=="R": g=g+sig
        vel=-g if gf else z-beta*g
        dz=np.zeros_like(x) if gf else -gamma*z-(1-beta*gamma)*g
        if channel=="F": dz=dz+sig
        return np.stack([vel,dz,gamma*(x-x0-v)])
    count=round(T/dt)
    coeff=np.empty((count,7,n,d))
    v_start=np.empty((count,n,d))
    k=np.zeros((16,3,n,d))
    y=np.stack([x0,beta*grad(x0),np.zeros_like(x0)])
    k[0]=field(y,0.)
    # Precompute the input at stage times. Every method receives the same samples.
    nodes=np.r_[DOP853.C,1.,DOP853.C_EXTRA]
    signals=vector_input(dt*(np.arange(count)[:,None]+nodes))
    allA=np.vstack([np.pad(DOP853.A,((0,0),(0,4))),np.pad(DOP853.B,(0,4))[None,:],DOP853.A_EXTRA])
    weighted=allA*dt
    for i in range(count):
        v_start[i]=y[2]
        for j in range(1,16):
            temp=y+(weighted[j,:j]@k[:j].reshape(j,-1)).reshape(y.shape)
            if j==12: y_next=temp
            k[j]=field(temp,signals[i,j])
        delta=y_next[2]-y[2]
        coeff[i,0]=delta
        coeff[i,1]=dt*k[0,2]-delta
        coeff[i,2]=2*delta-dt*(k[12,2]+k[0,2])
        coeff[i,3:]=(dt*DOP853.D@k[:,2].reshape(16,-1)).reshape(4,n,d)
        y=y_next
        k[0]=k[12]
    def mean(t,seed):
        idx=np.minimum((t/dt).astype(int),count-1)
        frac=(t/dt-idx)[:,None]
        v=np.zeros((len(t),d))
        for j in range(6,-1,-1):
            v+=coeff[idx,j,seed]
            v*=frac if j%2==0 else 1-frac
        v+=v_start[idx,seed]
        h=-np.expm1(-gamma*t)
        return x0[seed]+v/np.where(h==0,1.,h)[:,None]
    def norms(t,seed):
        return np.linalg.norm(grad(mean(t,seed)),axis=-1)
    ts=np.arange(0,T+cell/2,cell)
    vs=np.stack([norms(ts,np.full(len(ts),s)) for s in range(n)])
    assert np.isfinite(vs).all()
    seed,mid=np.where((vs[:,1:-1]<=vs[:,:-2]) & (vs[:,1:-1]<=vs[:,2:]))
    seed=np.r_[seed,np.arange(n),np.arange(n)]
    mid=np.r_[mid+1,np.zeros(n,int),np.full(n,len(ts)-1,int)]
    left=ts[np.maximum(mid-1,0)]
    right=ts[np.minimum(mid+1,len(ts)-1)]
    golden=(np.sqrt(5)-1)/2
    for j in range(50):
        a=right-golden*(right-left)
        b=left+golden*(right-left)
        keep=norms(a,seed)<=norms(b,seed)
        left,right=np.where(keep,left,a),np.where(keep,b,right)
    tmin=np.r_[(right+left)/2,np.zeros(n),np.full(n,T)]
    ids=np.r_[seed,np.arange(n),np.arange(n)]
    vals=norms(tmin,ids)
    out=[]
    for i,s in enumerate(seeds):
        indices=np.flatnonzero(ids==i)
        pos=indices[np.argmin(vals[indices])]
        avg=mean(tmin[pos:pos+1],ids[pos:pos+1])[0]
        curv=(2+40*np.pi**2*np.cos(2*np.pi*avg))/REG
        out.append(dict(problem=problem,wave=wave,dim=d,channel=channel,method=method,
            gamma=gamma,beta=beta,phase=phase,seed=s,minimum=vals[pos],tmin=tmin[pos],
            min_on_integer_grid=vs[i,::round(1/cell)].min(),
            endpoint_gradient=np.linalg.norm(grad(y[0,i])),avg_endpoint_gradient=vs[i,-1],
            rastrigin_eig_min=curv.min() if problem=="rastrigin" else np.nan,
            rastrigin_eig_max=curv.max() if problem=="rastrigin" else np.nan,
            rhs_calls=1+15*count,grid_spacing=cell))
    return out
