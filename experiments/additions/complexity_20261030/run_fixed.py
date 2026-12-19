"""Fixed-objective continuous time / accuracy study; see Supplementary Material 1."""
from pathlib import Path
import csv, hashlib, json, math, platform, time
import numpy as np
import scipy
from scipy.integrate import DOP853, solve_ivp, simpson
from scipy.special import gamma as Gamma

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
T_VALUES=[float(2**k) for k in range(6,13)]
CONDITIONS=[('unforced',2.,None),('L1',1.,0.),('L1p5',1.5,0.),
            ('L2',2.,0.),('rho_half',2.,1/28),('rho_critical',2.,1/14),
            ('rho_above',2.,1/7)]
BETA,D0,M,L,H=.4,.5,.2,1.6,3.
X0=np.array([2.5,-1.75]); direction=np.ones(2)/math.sqrt(2)

def value(x):
    return .1*np.sum(x*x,axis=0)+1-np.cos(x[0])+.7*(1-np.cos(1.3*x[1]))+.1*(1-np.cos(x[0]-x[1]))

def gradient(x):
    c=.1*np.sin(x[0]-x[1])
    return np.array([.2*x[0]+np.sin(x[0])+c,.2*x[1]+.91*np.sin(1.3*x[1])-c])

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def source_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


class StableDOP853(DOP853):
    """Keep the embedded error norm finite when both estimators are tiny."""
    def _estimate_error_norm(self, K, h, scale):
        # Equivalent to SciPy 1.10's ||e5||^2 / sqrt(||e5||^2 + .01 ||e3||^2).
        # hypot rescales internally, avoiding a subnormal square and a zero divisor.
        e5 = math.hypot(*(K.T.dot(self.E5) / scale))
        e3 = math.hypot(*(K.T.dot(self.E3) / scale))
        if not math.isfinite(e5 + e3):
            raise FloatingPointError("nonfinite local error estimate")
        if not e5:
            return 0.
        return (e5 / math.hypot(e5, .1*e3)) * abs(h) * e5 / math.sqrt(len(scale))


def checked_solution(sol):
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError("integration failed or returned a nonfinite state: " + sol.message)
    return sol


def run_case(model,condition,p,rho,T,tight):
    a=1/7 if rho is None else min(1/7,(1+2*rho)/(9-2/p))
    s=4/7 if rho is None else min(4/7,4*(1+2*rho)/(9-2/p))
    gam=D0*T**(-a); delta=1-BETA*gam
    budget=0. if rho is None else M*T**(-rho)
    Ip=float(Gamma(p+.5)/(math.sqrt(math.pi)*Gamma(p+1)))
    amp=budget/(T*Ip)**(1/p)
    g0=gradient(X0);z0=BETA*g0
    E0=delta*float(value(X0))+.5*np.dot(z0,z0)
    rtol,atol=(2e-10,2e-12) if tight else (2e-8,2e-10)
    def rhs(t,y):
        x,z,n=y[:2],y[2:4],y[4:6]
        g=gradient(x);error=amp*math.sin(math.pi*t/T)**2*direction
        h=-math.expm1(-gam*t)
        mean=X0 if t==0 else n/h
        gm=gradient(mean)
        if model=='force':
            dx=z-BETA*g;dz=-gam*z-delta*g+error
            work=np.dot(z,error)
        else:
            dx=z-BETA*(g+error);dz=-gam*z-delta*(g+error)
            work=-delta*np.dot(z,error)-BETA*delta*np.dot(g,error)
        diss=gam*np.dot(z,z)+BETA*delta*np.dot(g,g)
        return np.r_[dx,dz,gam*(x-n),h*h*math.hypot(*gm),diss,work]
    sol=solve_ivp(rhs,(0,T),np.r_[X0,z0,np.zeros(5)],method=StableDOP853,
                  rtol=rtol,atol=atol,dense_output=True,max_step=min(4,T/100))
    checked_solution(sol)
    # Dense residual sampling is independent of the integrated residual state.
    times=np.unique(np.r_[np.linspace(0,T,max(8193,int(T*8)+1)),np.geomspace(1e-8,min(T,64),1001)])
    y=sol.sol(times);h=-np.expm1(-gam*times)
    # Integrate the numerator directly to avoid cancellation against X0 at late times.
    means=np.divide(y[4:6],h,out=np.broadcast_to(X0[:,None],y[4:6].shape).copy(),where=h>0)
    norm=np.hypot(*gradient(means))
    if not np.isfinite(norm).all(): raise FloatingPointError("nonfinite sampled gradient")
    D=T-2*(-math.expm1(-gam*T))/gam+(-math.expm1(-2*gam*T))/(2*gam)
    A=float(sol.y[6,-1]/D); Aq=float(simpson(h*h*norm,x=times)/D)
    c0=2**(1/p-.5)*gam**(-(1-1/p))
    c=budget*c0 if model=='force' else budget*(delta*c0+BETA**(1/p)*math.sqrt(delta)*(2*L)**(1/p-.5))
    K=(c+math.sqrt(c*c+4*E0))/2
    rp=1/(1.5-1/p)
    R=K/(gam**1.5*math.sqrt(delta))+(0 if model=='force' else BETA*(rp*gam)**(-1/rp)*budget)
    U=(math.sqrt(gam*D)*K+np.linalg.norm(z0)*h[-1]**2/2)/(delta*D)+H*R*R/(2*D)
    U+=T**(1-1/p)*budget/((delta if model=='force' else 1)*D)
    energies=delta*value(y[:2])+.5*np.sum(y[2:4]**2,axis=0)
    energy_err=float(np.max(np.abs(energies+y[7]-E0-y[8]))/(1+E0))
    row=dict(model=model,condition=condition,p=p,rho=rho,T=T,tight=tight,a=a,s=s,
             gamma=gam,budget=budget,amplitude=amp,A=A,A_independent=Aq,
             m_grid=float(np.min(norm)),upper=U,ratio=A/U,
             energy_error=energy_err,quad_rel=abs(A-Aq)/max(A,1e-30),
             nfev=sol.nfev,solver_success=bool(sol.success),rtol=rtol,atol=atol)
    checks=[dict(check='solver',passed=bool(sol.success)),
            dict(check='quadrature',passed=row['quad_rel']<=2e-4,value=row['quad_rel']),
            dict(check='energy',passed=energy_err<=2e-6,value=energy_err),
            dict(check='upper',passed=A<=U*(1+2e-7),value=A/U),
            dict(check='budget',passed=abs(amp*(T*Ip)**(1/p)-budget)<=1e-12)]
    for c in checks:
        c['passed']=bool(c['passed'])
        c.update(model=model,condition=condition,T=T,tight=tight)
    if tight and T in (64.,1024.,4096.):
        ix=np.unique(np.r_[np.arange(0,len(times),max(1,len(times)//2000)),len(times)-1])
        write_csv(OUT/'trajectories'/f'fixed_{model}_{condition}_{int(T)}.csv',[
          dict(t=times[i],x1=y[0,i],x2=y[1,i],mean1=means[0,i],mean2=means[1,i],gradient_norm=norm[i]) for i in ix])
    return row,checks

def main():
    (OUT/'trajectories').mkdir(parents=True,exist_ok=True)
    rows,checks=[],[];start=time.perf_counter()
    for model in ('force','report'):
      for condition,p,rho in CONDITIONS:
       if model=='report' and rho is None:continue
       for T in T_VALUES:
        pair=[]
        for tight in (False,True):
            row,cs=run_case(model,condition,p,rho,T,tight);rows.append(row);checks.extend(cs);pair.append(row)
        err=abs(pair[0]['A']-pair[1]['A'])/max(pair[1]['A'],1e-30)
        checks.append(dict(check='dual_A',passed=err<=2e-5,value=err,model=model,condition=condition,T=T))
        print('FIXED',model,condition,int(T),'A',pair[1]['A'],'dual',err,flush=True)
        (OUT/'fixed_progress.json').write_text(json.dumps(dict(rows=rows,checks=checks)),encoding='utf-8')
    slopes=[]
    for model in ('force','report'):
     for condition,_,_ in CONDITIONS:
      rr=[r for r in rows if r['tight'] and r['model']==model and r['condition']==condition]
      if not rr:continue
      slope=-float(np.polyfit(np.log([r['T'] for r in rr[-4:]]),np.log([r['A'] for r in rr[-4:]]),1)[0])
      slopes.append(dict(model=model,condition=condition,s_observed=slope,s_theorem=rr[0]['s']))
    result=dict(rows=rows,checks=checks,slopes=slopes,summary=dict(integrations=len(rows),
      checks=len(checks),failed=sum(not c['passed'] for c in checks),elapsed_seconds=time.perf_counter()-start),
      versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
      source_sha256=source_digest(__file__))
    (OUT/'fixed_results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    write_csv(OUT/'fixed_results.csv',rows)
    write_csv(OUT/'fixed_slopes.csv',slopes)
    print(json.dumps(result['summary']),flush=True)
    if result['summary']['failed']:raise SystemExit('Retained failed checks: inspect fixed_results.json')

if __name__=='__main__':main()
