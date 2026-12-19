"""Evaluate explicit difficult families and independently integrate selected DINs.

The reference curves use exact orbit/filter formulas plus a scalar guard solve.
They are not fitted residual curves. Every plotted residual evaluates grad f at
the full-prefix average. The ODE audit integrates the original state equations.
See Supplementary Material 1 for admissibility and the gradient bound at every output time.
"""
from pathlib import Path
import argparse, json, math, platform, time
from concurrent.futures import ProcessPoolExecutor
import scipy
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize_scalar
from run_fixed import write_csv, checked_solution, source_digest

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
BETA,D0,M,OMEGA,KAPPA=.4,.5,.2,8.,.1
C0=KAPPA*(M/(D0**2*OMEGA*math.sqrt(OMEGA**2+1)))**2
T_VALUES=[float(2**k) for k in range(8,21)]
RHOS=[0.,1/56,1/28,3/56,1/14,5/56,3/28,1/7]

def step(v):
    u=min(max(v,0.),1.) if np.isscalar(v) else np.clip(v,0.,1.)
    return u**3*(10+u*(-15+6*u))
def step_der(v):
    u=min(max(v,0.),1.) if np.isscalar(v) else np.clip(v,0.,1.)
    return 30*u*u*(1-u)**2
def step_int(v):
    return 2.5*v**4-3*v**5+v**6
def cutoff(r):
    u=(r-.55)/.3
    return 1-step(u),-step_der(u)/.3
SMAX=float(minimize_scalar(lambda s:-s*cutoff(s)[0],bounds=(.55,.85),method='bounded',options={'xatol':1e-15}).x)
MU=SMAX*cutoff(SMAX)[0]

def exponents(nu,p,rho):
    den=4+nu*(5-2/p)
    return min(nu/(4+3*nu),nu*(1+2*rho)/den),min(2*(1+nu)/(4+3*nu),2*(1+nu)*(1+2*rho)/den)

class Family:
    def __init__(self,kind,T,nu=1.,rho=0.,schedule='optimal'):
        self.kind,self.T,self.nu,self.rho,self.schedule=kind,T,nu,rho,schedule
        self.a,self.s=exponents(nu,2.,rho)
        if kind == 'unforced':
            self.a = nu/(4+3*nu)
            self.s = 2*(1+nu)/(4+3*nu)
        elif schedule == 'baseline':
            self.a = nu/(4+3*nu)
        # s is the class rate. The two families depend on the chosen friction.
        platform = (1+self.a)/2
        loop = (1+nu)*(.5+rho-2*self.a)
        self.s_branch = loop if kind == 'loop' else platform
        self.s_envelope = self.s if kind == 'unforced' else min(platform,loop)
        self.gamma=D0*T**(-self.a);self.delta=1-BETA*self.gamma
        self.U=self.gamma*T
        if kind=='loop':
            def integrand(u,tail=False):
                b=(1-step(u)) if tail else step(u)
                db=-step_der(u) if tail else step_der(u)
                return OMEGA**4*b**4+OMEGA**2*(db+b)**2
            self.Jstart=quad(integrand,0,1,epsabs=1e-10,epsrel=1e-12)[0]
            self.Jtail=quad(lambda u:integrand(u,True),0,1,epsabs=1e-10,epsrel=1e-12)[0]
            self.J=self.Jstart+(self.U-1)*OMEGA**2*(OMEGA**2+1)+self.Jtail
            self.R=M*T**(-rho)/(self.gamma**1.5*math.sqrt(self.J))
            self.G=KAPPA*self.R**(1+nu)
            self.g=self.G/4
            self.D=20*self.g/self.gamma**2
            self.w=self.g**(1/(1+nu))
            Ecore=MU*self.G*self.R
        else:
            self.R=0.;self.G=0.
            self.g=C0*math.sqrt(self.gamma/(D0*T))
            self.D=2*self.g*T/self.gamma
            self.w=self.g**(1/(1+nu))
            Ecore=0.
        self.Eguard=self.g*(self.D+self.w/2)
        self.Eother=Ecore+self.Eguard
        assert self.Eother<.1 and self.g<1
        self.cpad=math.sqrt(1-self.g*self.g)
        self.lam=self.cpad**2/(1-2*self.Eother)
        self.v0=(1-2*self.Eother)/self.cpad
        # Five coordinates; the fifth adds fixed nonconvexity away from the orbit.
        self.x0=np.array([self.R,0.,0.,self.v0,0.])
        self._guard=None;self._start=None

    def gradient(self,x):
        x=np.asarray(x);out=np.zeros_like(x)
        if self.kind=='loop':
            r=np.sqrt(x[0]**2+x[1]**2);s=r/self.R
            chi,dchi=cutoff(s)
            fac=np.divide(x[0]*dchi,self.R*r,out=np.zeros_like(r),where=r>0)
            out[0]=self.G*(chi+fac*x[0]);out[1]=self.G*fac*x[1]
        out[2]=-self.g*(1-step((x[2]-self.D)/self.w))
        out[3]=self.lam*x[3]
        out[4]=.2*x[4]+np.sin(x[4])
        return out

    def force(self,t):
        if self.kind!='loop':return np.zeros(5)
        u=self.gamma*t
        if u<0 or u>self.U+1:return np.zeros(5)
        if u<1:
            b=step(u);db=step_der(u);angle=OMEGA*step_int(u)
        elif u<=self.U:
            b=1.;db=0.;angle=OMEGA*(u-.5)
        else:
            v=u-self.U;b=1-step(v);db=-step_der(v)
            angle=OMEGA*(self.U-.5+v-step_int(v))
        val=self.R*self.gamma**2*complex(-OMEGA**2*b*b,OMEGA*(db+b))*np.exp(1j*angle)
        return np.array([val.real,val.imag,0.,0.,0.])

    def core_reference(self,t):
        t=np.atleast_1d(t);u=self.gamma*t
        if self.kind!='loop':return np.zeros((2,len(t))),np.zeros((2,len(t)))
        if self._start is None:
            def rhs(v,n):
                z=np.exp(1j*OMEGA*step_int(v))
                return [z.real-n[0],z.imag-n[1]]
            self._start=solve_ivp(rhs,(0,1),[0.,0.],method='DOP853',rtol=2e-12,atol=2e-14,dense_output=True,max_step=.02)
            checked_solution(self._start)
        angle=OMEGA*(u-.5)
        startup=u<=1;angle[startup]=OMEGA*step_int(u[startup])
        x=self.R*np.exp(1j*angle)
        n=np.empty(len(t),complex)
        if np.any(startup):
            a=self._start.sol(u[startup]);n[startup]=a[0]+1j*a[1]
        v=u[~startup]-1
        n1=complex(*self._start.y[:,-1])
        n[~startup]=np.exp(-v)*n1+np.exp(.5j*OMEGA)*(np.exp(1j*OMEGA*v)-np.exp(-v))/(1+1j*OMEGA)
        h=-np.expm1(-u)
        avg=np.divide(self.R*n,h,out=np.full(len(t),complex(self.R,0)),where=h>0)
        return np.array([x.real,x.imag]),np.array([avg.real,avg.imag])

    def pad_reference(self,t):
        t=np.atleast_1d(t)
        b=self.gamma+BETA*self.lam
        disc=np.sqrt(complex(b*b-4*self.lam))
        r1=(-b+disc)/2;r2=(-b-disc)/2
        c1=-r2/(r1-r2);c2=r1/(r1-r2)
        x=self.v0*(c1*np.exp(r1*t)+c2*np.exp(r2*t))
        n=self.gamma*self.v0*(c1*(np.exp(r1*t)-np.exp(-self.gamma*t))/(r1+self.gamma)+c2*(np.exp(r2*t)-np.exp(-self.gamma*t))/(r2+self.gamma))
        h=-np.expm1(-self.gamma*t)
        avg=np.divide(n,h,out=np.full(len(t),complex(self.v0)),where=h>0)
        return x.real,avg.real

    def guard_reference(self,t):
        t=np.atleast_1d(t);u=self.gamma*t
        scale=self.g/self.gamma**2
        if self.kind!='loop':
            # The whole trajectory and its convex averages remain on the slope.
            q=scale*(u+np.expm1(-u))
            n=scale*(u-2+(u+2)*np.exp(-u))
            h=-np.expm1(-u)
            avg=np.divide(n,h,out=np.zeros(len(t)),where=h>0)
            small=u<1e-3
            if np.any(small):
                v=u[small]
                # Stable convolution series; q starts with u^2/2.
                nsmall=v**3/6-v**4/12+v**5/40-v**6/180+v**7/1008
                avg[small]=scale*np.divide(nsmall,h[small],out=np.zeros(len(v)),where=h[small]>0)
            return q,avg
        if self._guard is None:
            dn=self.D/scale;wn=self.w/scale
            def rhs(v,y):
                shape=1-step((y[0]-dn)/wn)
                return [y[1]+BETA*self.gamma*shape,-y[1]+self.delta*shape,y[0]-y[2]]
            # Resolve the transient, then integrate the smooth, slow tail.
            stop=min(100.,self.U)
            first=solve_ivp(rhs,(0,stop),[0.,-BETA*self.gamma,0.],method='DOP853',rtol=2e-11,atol=2e-13,dense_output=True,max_step=.3)
            checked_solution(first)
            second=None
            if self.U>stop:
                second=solve_ivp(rhs,(stop,self.U),first.y[:,-1],method='DOP853',rtol=2e-11,atol=2e-13,dense_output=True,max_step=5.)
                checked_solution(second)
            self._guard=(first,second,stop)
        first,second,stop=self._guard
        y=np.empty((3,len(t)));early=u<=stop
        y[:,early]=first.sol(u[early])
        if np.any(~early):y[:,~early]=second.sol(u[~early])
        h=-np.expm1(-u)
        avg=scale*np.divide(y[2],h,out=np.zeros(len(t)),where=h>0)
        return scale*y[0],avg

    def reference(self,t):
        t=np.atleast_1d(t)
        x=np.zeros((5,len(t)));avg=x.copy()
        x[:2],avg[:2]=self.core_reference(t)
        x[2],avg[2]=self.guard_reference(t)
        x[3],avg[3]=self.pad_reference(t)
        return x,avg

    def sample(self,save=False):
        u=np.unique(np.r_[np.linspace(0,min(40,self.U),3201),np.linspace(0,self.U,2001),np.geomspace(1e-8,self.U,1201)])
        t=u/self.gamma
        x,avg=self.reference(t)
        grad=self.gradient(avg);norm=np.linalg.norm(grad,axis=0)
        m=float(np.min(norm));floor=self.G/4 if self.kind=='loop' else self.g
        early=u<=8;late=u>=8
        row=dict(kind=self.kind,T=self.T,nu=self.nu,rho=self.rho,schedule=self.schedule,
             gamma=self.gamma,a=self.a,s_theorem=self.s,R=self.R,G=self.G,g=self.g,
             m_grid=m,floor=floor,minimum_over_floor=m/floor,
             initial_f=.5,initial_gradient_norm=float(np.linalg.norm(self.gradient(self.x0))),
             Eother=self.Eother,samples=len(t),
             early_min_guard=float(np.min(np.abs(grad[2,early]))),
             late_max_mean_radius_ratio=float(np.max(np.linalg.norm(avg[:2,late],axis=0))/self.R) if self.kind=='loop' else 0.,
             normalized_m=m*self.T**self.s,
             s_branch=self.s_branch,s_envelope=self.s_envelope,
             branch_scaled_m=m*self.T**self.s_branch,
             envelope_scaled_m=m*self.T**self.s_envelope)
        if save:
            write_csv(OUT/'trajectories'/f'hard_{self.kind}_{self.schedule}_{self.nu}_{self.rho}_{int(self.T)}.csv',[
              dict(t=t[i],x1=x[0,i],x2=x[1,i],mean1=avg[0,i],mean2=avg[1,i],guard_mean=avg[2,i],pad_mean=avg[3,i],gradient_norm=norm[i],floor=floor) for i in range(len(t))])
        return row

def audit(fam,tight):
    """Original force/report equations with an independently integrated filter."""
    gam,delta=fam.gamma,fam.delta
    x0=fam.x0;g0=fam.gradient(x0);z0=BETA*g0
    n=5
    rtol,atol=(1e-11,1e-13) if tight else (1e-9,1e-11)
    # scaled core states improve componentwise accuracy; no projection is used.
    scales=np.array([max(fam.R,1e-4),max(fam.R,1e-4),max(fam.D,1e-4),1.,1.])
    def rhs(t,y):
        xf=y[:5]*scales;zf=y[5:10]*scales;nf=y[10:15]*scales
        xr=y[15:20]*scales;zr=y[20:25]*scales;nr=y[25:30]*scales
        eta=y[30:35]*scales;r=fam.force(t)
        gf=fam.gradient(xf);gr=fam.gradient(xr)
        return np.r_[(zf-BETA*gf)/scales,(-gam*zf-delta*gf+r)/scales,gam*(xf-nf)/scales,
                     (zr-BETA*(gr+eta))/scales,(-gam*zr-delta*(gr+eta))/scales,gam*(xr-nr)/scales,
                     (-eta-r)/(BETA*scales),np.dot(r,r),np.dot(eta,eta)]
    state=np.r_[x0/scales,z0/scales,np.zeros(5),x0/scales,z0/scales,np.zeros(12)]
    end=fam.T+(1/gam if fam.kind=='loop' else 0)+12*BETA
    sol=solve_ivp(rhs,(0,end),state,method='DOP853',rtol=rtol,atol=atol,dense_output=True,max_step=1.)
    checked_solution(sol)
    times=np.unique(np.r_[np.linspace(0,fam.T,4001),np.linspace(0,min(fam.T,8/gam),1601)])
    y=sol.sol(times);h=-np.expm1(-gam*times)
    xf=y[:5]*scales[:,None];xr=y[15:20]*scales[:,None]
    af=np.divide(y[10:15]*scales[:,None],h,out=np.repeat(x0[:,None],len(times),axis=1),where=h>0)
    ar=np.divide(y[25:30]*scales[:,None],h,out=np.repeat(x0[:,None],len(times),axis=1),where=h>0)
    ref,avg=fam.reference(times)
    referr=float(np.max(np.linalg.norm((xf-ref)/scales[:,None],axis=0)))
    avgerr=float(np.max(np.linalg.norm((af-avg)/scales[:,None],axis=0)))
    transfer=float(np.max(np.linalg.norm((xf-xr)/scales[:,None],axis=0)))
    mf=float(np.min(np.linalg.norm(fam.gradient(af),axis=0)))
    mr=float(np.min(np.linalg.norm(fam.gradient(ar),axis=0)))
    rnorm=math.sqrt(max(0.,sol.y[35,-1]))
    etail=sol.y[30:35,-1]*scales
    enorm=math.sqrt(max(0.,sol.y[36,-1]+BETA*np.dot(etail,etail)/2))
    budget=0. if fam.kind!='loop' else M*fam.T**(-fam.rho)
    floor=fam.G/4 if fam.kind=='loop' else fam.g
    row=dict(kind=fam.kind,T=fam.T,nu=fam.nu,rho=fam.rho,tight=tight,
      source='direct_original_ODE',solver_success=bool(sol.success),nfev=sol.nfev,
      reference_scaled_error=referr,average_scaled_error=avgerr,transfer_scaled_error=transfer,
      m_force=mf,m_report=mr,floor=floor,budget=budget,force_norm=rnorm,report_full_norm=enorm,
      force_budget_rel=abs(rnorm-budget)/max(budget,1e-30),rtol=rtol,atol=atol)
    checks=[('solver',sol.success),('reference',referr<2e-6),('average',avgerr<2e-6),
       ('transfer',transfer<2e-6),('sampled_floor',min(mf,mr)>=floor*(1-1e-4)),
       ('force_budget',abs(rnorm-budget)<=max(1e-12,budget*2e-5)),('report_budget',enorm<=budget*(1+2e-5)+1e-12)]
    return row,[dict(check=k,passed=bool(v),kind=fam.kind,T=fam.T,nu=fam.nu,rho=fam.rho,tight=tight) for k,v in checks]

def sample_case(args):
    kind,T,nu,rho,schedule = args
    f = Family(kind,T,nu,rho,schedule)
    save = (T in (256.,65536.) if kind == 'unforced' else
            T == 1024. and rho in (0.,1/14) and schedule == 'optimal')
    row = f.sample(save)
    if kind == 'unforced':
        return row, [dict(check='unforced_floor',passed=row['minimum_over_floor']>=1-1e-8,T=T,nu=nu)]
    info = dict(kind=kind,T=T,rho=rho,schedule=schedule)
    checks = [dict(check='family_floor',passed=row['minimum_over_floor']>=1-1e-6,**info)]
    if kind == 'loop':
        checks.extend([dict(check='interior',passed=row['late_max_mean_radius_ratio']<.55,**info),
                       dict(check='early_guard',passed=row['early_min_guard']>=f.g*(1-1e-8),**info)])
    return row, checks


def audit_case(args):
    kind,T,nu,rho,tight = args
    return audit(Family(kind,T,nu,rho),tight)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    args = parser.parse_args()
    (OUT/'trajectories').mkdir(parents=True,exist_ok=True)
    rows=[]; checks=[]; audits=[]; start=time.perf_counter()
    tasks = [('unforced',T,nu,0.,'optimal') for nu in (0.,.5,1.) for T in T_VALUES]
    tasks += [(k,T,1.,r,s) for s in ('optimal','baseline') for r in RHOS
              for T in T_VALUES for k in ('loop','platform')]
    configs=[('loop',256.,1.,0.),('loop',1024.,1.,0.),('loop',1024.,1.,1/14),
             ('unforced',256.,0.,0.),('unforced',1024.,.5,0.),('unforced',1024.,1.,0.)]
    with ProcessPoolExecutor(args.workers) as pool:
        for row,cs in pool.map(sample_case,tasks):
            rows.append(row)
            checks.extend(cs)
            if len(rows)%26 == 13:
                print('Reference cases',len(rows),'/',len(tasks),flush=True)
        for row,cs in pool.map(audit_case,[(*x,t) for x in configs for t in (False,True)]):
            audits.append(row)
            checks.extend(cs)
            print('Independent ODE checks',len(audits),flush=True)
    slopes=[]
    for schedule in ('optimal','baseline'):
      for rho in RHOS:
        rr=[]
        for T in T_VALUES:
          subset=[r for r in rows if r['schedule']==schedule and r['rho']==rho and r['T']==T and r['kind'] in ('loop','platform')]
          rr.append(dict(T=T,m=max(r['m_grid'] for r in subset)))
        sp=-float(np.polyfit(np.log([r['T'] for r in rr[-4:]]),np.log([r['m'] for r in rr[-4:]]),1)[0])
        theory=min(4/7,.5+rho) if schedule=='optimal' else min(4/7,3/7+2*rho)
        slopes.append(dict(schedule=schedule,rho=rho,s_measured=sp,s_prediction=theory))
    result=dict(rows=rows,audits=audits,checks=checks,slopes=slopes,
      constants=dict(beta=BETA,d0=D0,M=M,omega_ratio=OMEGA,kappa=KAPPA,C0=C0,MU=MU),
      summary=dict(reference_cases=len(rows),joint_force_report_integrations=len(audits),
         checks=len(checks),failed=sum(not c['passed'] for c in checks),elapsed_seconds=time.perf_counter()-start),
      versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
      source_sha256=source_digest(__file__))
    (OUT/'hard_results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    write_csv(OUT/'hard_results.csv',rows);write_csv(OUT/'hard_audits.csv',audits);write_csv(OUT/'hard_slopes.csv',slopes)
    print(json.dumps(result['summary']),flush=True)
    if result['summary']['failed']:raise SystemExit('Retained failed checks: inspect hard_results.json')

if __name__=='__main__':main()
