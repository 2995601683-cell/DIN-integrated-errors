"""Independent value/gradient and initial-normalization checks for the figures."""
from pathlib import Path
import json,numpy as np
from run_hard_families import Family,cutoff,step,step_int,MU
ROOT=Path(__file__).resolve().parent

def value(fam,x):
    r=np.linalg.norm(x[:2])
    core=0. if fam.kind!='loop' else fam.G*x[0]*cutoff(r/fam.R)[0]+MU*fam.G*fam.R
    u=(x[2]-fam.D)/fam.w
    if u<=0:guard=fam.g*(fam.D-x[2]+fam.w/2)
    elif u>=1:guard=0.
    else:guard=fam.g*fam.w*(.5-u+step_int(u))
    return core+guard+.5*fam.lam*x[3]**2+.1*x[4]**2+1-np.cos(x[4])

checks=[]
for kind,T,nu,rho in [('loop',256.,1.,0.),('loop',2**20,1.,1/14),
                     ('unforced',256.,0.,0.),('unforced',2**20,.5,0.),('unforced',2**20,1.,0.)]:
    f=Family(kind,T,nu,rho)
    err=abs(value(f,f.x0)-.5)
    checks.append(dict(check='value_initialization',kind=kind,T=T,nu=nu,value=err,passed=bool(err<1e-14)))
    # Evaluate each tiny component alone to avoid loss against the O(1) pad value.
    if kind=='loop':
      for loc in ([.2,.1],[.61,.05],[.75,.1],[1.,0.]):
        x=np.array([loc[0]*f.R,loc[1]*f.R,f.D+f.w,0.,0.]);g=f.gradient(x)
        def core(y):return f.G*y[0]*cutoff(np.linalg.norm(y[:2])/f.R)[0]
        for j in (0,1):
            d=np.zeros(5);d[j]=f.R*1e-5
            fd=(core(x+d)-core(x-d))/(2*d[j]);err=abs(fd-g[j])/f.G
            checks.append(dict(check='core_gradient_difference',kind=kind,T=T,point=loc,coordinate=j,value=err,passed=bool(err<1e-6)))
    u=.4;h=1e-5
    V=lambda v:f.g*f.w*(.5-v+step_int(v))
    fd=(V(u+h)-V(u-h))/(2*h*f.w)
    x=np.array([f.R,0.,f.D+u*f.w,0.,0.]);err=abs(fd-f.gradient(x)[2])/f.g
    checks.append(dict(check='guard_gradient_difference',kind=kind,T=T,nu=nu,value=err,passed=bool(err<1e-6)))
result=dict(checks=checks,summary=dict(checks=len(checks),failed=sum(not c['passed'] for c in checks)))
(ROOT/'results/potential_checks.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result['summary']))
assert result['summary']['failed']==0
