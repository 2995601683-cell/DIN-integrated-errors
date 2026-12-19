"""Recompute the numerical invariants from individual measurements."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'experiments' / 'additions' / 'complexity_20261030'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=0, equal_nan=False)


def mirror(path, rows):
    with path.open(encoding='utf-8-sig', newline='') as f:
        table = csv.DictReader(f)
        require(len(table.fieldnames)==len(rows[0]) and set(table.fieldnames)==set(rows[0]), path)
        for n, row in enumerate(rows, start=2):
            rec = next(table, None)
            require(rec is not None and set(rec)==set(row), (path,n))
            for k, v in row.items():
                if type(v) in (float,int):
                    require(math.isfinite(v) and float(rec[k]) == v, (path,n,k))
                else:
                    require(rec[k] == ('' if v is None else str(v)), (path,n,k))
        require(next(table,None) is None, path)


def record(base, name, count):
    data=json.loads((base/'results'/(name+'.json')).read_text(encoding='utf-8'))
    checks=data['checks']
    require(len(checks)==count==data['summary']['checks'] and data['summary']['failed']==0, name)
    require(all(c['passed'] is True for c in checks), name)
    if 'rows' in data:
        solver={'fixed_results':'run_fixed.py','hard_results':'run_hard_families.py'}[name]
        body=(base/solver).read_bytes().replace(b'\r\n',b'\n')
        digest=hashlib.sha256(body).hexdigest()
        require(data['source_sha256']==digest, 'Unexpected solver version for '+name)
        mirror(base/'results'/(name+'.csv'),data['rows'])
    return data


def bound(r):
    T=r['T'];p=r['p'];rho=r['rho'];beta=.4
    a=1/7 if rho is None else min(1/7,(1+2*rho)/(9-2/p))
    s=4/7 if rho is None else min(4/7,4*(1+2*rho)/(9-2/p))
    g=.5*T**(-a);d=1-beta*g
    B=0. if rho is None else .2*T**(-rho)
    I=quad(lambda u:math.sin(math.pi*u)**(2*p),0.,1.,epsabs=1e-13,epsrel=1e-13)[0]
    np.testing.assert_allclose([a,s,g,B,B/(T*I)**(1/p)],[r[k] for k in ['a','s','gamma','budget','amplitude']],rtol=3e-12,atol=0)
    x,y=2.5,-1.75
    f=.1*(x*x+y*y)+2*math.sin(.5*x)**2+1.4*math.sin(.65*y)**2+.2*math.sin(.5*(x-y))**2
    mixed=.1*math.sin(x-y)
    z=beta*math.hypot(.2*x+math.sin(x)+mixed,.2*y+.91*math.sin(1.3*y)-mixed)
    E=d*f+z*z/2
    h=lambda t:-math.expm1(-g*t)
    D=quad(lambda t:h(t)**2,0.,T,epsabs=2e-12,epsrel=2e-12)[0]
    c0=2**(1/p-.5)/g**(1-1/p)
    b=B*c0 if r['model']=='force' else B*(d*c0+beta**(1/p)*math.sqrt(d)*(2*1.6)**(1/p-.5))
    K=.5*b+math.hypot(.5*b,math.sqrt(E))
    rp=1/(1.5-1/p)
    radius=K/math.sqrt(g**3*d)
    if r['model']=='report':radius+=beta*B/(rp*g)**(1/rp)
    direct=B*T**(1-1/p)/(d if r['model']=='force' else 1.)
    U=((K*math.sqrt(g*D)+.5*z*h(T)**2)/d+1.5*radius**2+direct)/D
    return U


def fixed_checks(data):
    rows=data['rows']
    inputs={'unforced':(2,None),'L1':(1,0),'L1p5':(1.5,0),'L2':(2,0),
            'rho_half':(2,1/28),'rho_critical':(2,1/14),'rho_above':(2,1/7)}
    expected={(m,c,2**k,t) for m in ('force','report') for c in inputs
              if m=='force' or c!='unforced' for k in range(6,13) for t in (False,True)}
    values={}
    for r in rows:
        key=r['model'],r['condition'],r['T'],r['tight']
        require(key in expected and key not in values, key)
        require((r['p'],r['rho'])==inputs[key[1]] and r['solver_success'], key)
        u=bound(r)
        a=r['A']
        require(0<r['m_grid']<=a<=u*(1+2e-7) and a>0, key)
        close([r['upper'],r['ratio'],r['quad_rel']],
              [u,a/u,abs(a-r['A_independent'])/a])
        require(0<=r['quad_rel']<=2e-4 and 0<=r['energy_error']<=2e-6, key)
        values[key]=a
    require(set(values)==expected, 'missing fixed case')
    remaining={(m,c) for m,c,_,_ in expected}
    for fit in data['slopes']:
        model,cond=fit['model'],fit['condition']
        remaining.remove((model,cond))
        series=sorted((r['T'],r['A'],r['s']) for r in rows if r['tight']
                      and r['model']==model and r['condition']==cond)
        t,y,s=zip(*series[-4:])
        close([fit['s_observed'],fit['s_theorem']],[-np.polyfit(np.log(t),np.log(y),1)[0],s[0]])
    require(not remaining,'incomplete fixed slopes')
    for key,a in values.items():
        if not key[-1]:
            tight=values[key[:-1]+(True,)]
            require(abs(a/tight-1)<=2e-5,key)


def hard_checks(data):
    rho_grid=[0.,1/56,1/28,3/56,1/14,5/56,3/28,1/7]
    horizons=[2**k for k in range(8,21)]
    expected={('unforced','optimal',nu,0.,t) for nu in (0,.5,1) for t in horizons}
    expected.update((k,s,1.,rho,t) for s in ('baseline','optimal') for rho in rho_grid
                    for t in horizons for k in ('loop','platform'))
    seen={}
    for r in data['rows']:
        key=kind,schedule,nu,rho,T=tuple(r[k] for k in ('kind','schedule','nu','rho','T'))
        require(key in expected and key not in seen,key)
        m=r['m_grid']
        require(m>0 and r['floor']>0 and r['initial_f']==.5 and r['samples']>0,key)
        if kind=='unforced':
            a=nu/(4+3*nu)
            s=branch=envelope=2*(1+nu)/(4+3*nu)
        else:
            a=1/7 if schedule=='baseline' else min(1/7,(1+2*rho)/8)
            s=min(4/7,.5+rho)
            branch=(1+a)/2 if kind=='platform' else 1+2*rho-4*a
            envelope=s if schedule=='optimal' else min(4/7,3/7+2*rho)
        close([r[k] for k in ('a','gamma','s_theorem','s_branch','s_envelope','normalized_m',
                              'branch_scaled_m','envelope_scaled_m','minimum_over_floor')],
              [a,.5*T**(-a),s,branch,envelope,m*T**s,m*T**branch,m*T**envelope,m/r['floor']])
        require(m/r['floor']>=1-(1e-8 if kind=='unforced' else 1e-6),key)
        if kind=='loop':
            require(0<=r['late_max_mean_radius_ratio']<.55 and r['early_min_guard']>=r['g']*(1-1e-8),key)
            close(r['floor'],r['G']/4)
        else:
            close(r['floor'],data['constants']['C0']*math.sqrt(2*r['gamma']/T))
        seen[key]=r
    require(set(seen)==expected,'missing constructed case')
    pending={(s,rho) for rho in rho_grid for s in ('baseline','optimal')}
    for fit in data['slopes']:
        s,rho=fit['schedule'],fit['rho']
        pending.remove((s,rho))
        ys=[max(seen[k,s,1.,rho,t]['m_grid'] for k in ('loop','platform')) for t in horizons[-4:]]
        close(fit['s_measured'],-np.polyfit(np.log(horizons[-4:]),np.log(ys),1)[0])
        close(fit['s_prediction'],seen['loop',s,1.,rho,256]['s_envelope'])
    require(not pending,'incomplete slope table')
    configs=[('loop',256,1,0),('loop',1024,1,0),('loop',1024,1,1/14),
             ('unforced',256,0,0),('unforced',1024,.5,0),('unforced',1024,1,0)]
    remaining={(*row,t) for row in configs for t in (False,True)}
    for r in data['audits']:
        kind,T,nu,rho,tight=(r[k] for k in ('kind','T','nu','rho','tight'))
        remaining.remove((kind,T,nu,rho,tight))
        key=(kind,'optimal',nu,rho,T)
        close(r['floor'],seen[key]['floor'])
        require(r['solver_success'] and min(r['m_force'],r['m_report'])>=r['floor']*(1-1e-4),key)
        for field in ('reference_scaled_error','average_scaled_error','transfer_scaled_error'):
            require(0<=r[field]<2e-6,(key,field))
        budget=.2*T**(-rho) if kind=='loop' else 0.
        err=abs(r['force_norm']-budget)
        close([r['budget'],r['force_budget_rel']],[budget,err/max(1e-30,budget)])
        require(err<=max(1e-12,budget*2e-5) and 0<=r['report_full_norm']<=budget*(1+2e-5)+1e-12,key)
    require(not remaining,'missing ODE check')


def verify_continuous(base=BASE):
    fixed=record(base,'fixed_results',1001)
    hard=record(base,'hard_results',955)
    mirror(base/'results/hard_audits.csv',hard['audits'])
    mirror(base/'results/hard_slopes.csv',hard['slopes'])
    mirror(base/'results/fixed_slopes.csv',fixed['slopes'])
    fixed_checks(fixed)
    hard_checks(hard)
    thresholds={'value_initialization':1e-14,'core_gradient_difference':1e-6,
                'guard_gradient_difference':1e-6}
    for c in record(base,'potential_checks',26)['checks']:
        require(0<=c['value']<thresholds[c['check']],c)
    print('Checked 182 bounds, 455 constructed cases, 16 slopes and 12 ODE integrations.')



def compare_release(reference, fresh, full, waves):
    """Compare against the immutable input snapshot, not a file just rewritten."""
    import pandas as pd

    def table(folder,name,keys):
        df=pd.read_csv(folder/name,dtype={'wave':str},float_precision='round_trip')
        return df.set_index(keys,verify_integrity=True).sort_index()

    def compare(name,keys,fields,rtol,atol=0.):
        orig=table(reference,name,keys)
        new=table(fresh,name,keys)
        pd.testing.assert_index_equal(orig.index,new.index,exact=False)
        np.testing.assert_allclose(new[fields].values,orig[fields].values,
                                   rtol=rtol,atol=atol,equal_nan=False,err_msg=name)
        return new

    group=['obj','ch','wave']
    flags=['terminal_switch','terminal_switch_tight']
    old=table(reference,'round2/checks/wave_summary.csv',group)
    new=table(fresh,'round2/checks/wave_summary.csv',group)
    pd.testing.assert_frame_equal(old[flags],new[flags])
    if len(new)!=28 or new.terminal_switch.sum()!=16:
        raise ValueError('Endpoint ranking differs from the published comparison')
    compare('round2/checks/wave_pairs.csv',group+['seed'],
            ['m','end_m','m_tight','end_m_tight'],5e-4 if waves else 1e-10)
    compare('round2/checks/pulse_summary.csv',['obj','ch'],
            ['m','m_pre','m_active','m_post','end_m'],5e-4 if waves else 1e-10)
    if full:
        solver='experiments/additions/complexity_20261030/results/'
        compare(solver+'fixed_results.csv',['model','condition','T','tight'],['A','upper'],1e-6)
        compare(solver+'hard_results.csv',['kind','schedule','nu','rho','T'],
                ['m_grid','normalized_m','s_branch','s_envelope'],1e-7)
        compare(solver+'hard_audits.csv',['kind','nu','rho','T','tight'],
                ['m_force','m_report','force_norm','report_full_norm'],1e-6)
    starts=['channel','method','seed']
    gkeys=starts+['gamma']
    c='coupled20/friction_check/budget93_'
    if full:
        for name in ('rastrigin20/validation93.csv.gz', c+'validation.csv'):
            compare(name,gkeys,['minimum'],1e-5,1e-15)
    tests=[('rastrigin20/confirmation.csv',1400),(c+'F.csv',1700),
           (c+'G.csv',1800),(c+'Fhalf.csv',1700)]
    for name,first in tests:
        t=compare(name,starts,['minimum','gamma','beta'],1e-5,1e-15)
        require(len(t)==40 and set(t.index.get_level_values('seed'))==set(range(first,first+10)),name)
        require((t['beta']==t.index.get_level_values('method').map({'HB':0.,'DIN':.4})).all(),name)
    if waves:
        compare('sensitivity/crossmean.csv',['obj','ch','seed'],
                ['original','both_HB','both_DIN','instant'],1e-4)
        compare('sensitivity/wave_raw.csv',group+['seed','beta'],['m','end_m'],5e-4)
    print('Paired metrics and ranking switches match the release by group.')


if __name__ == '__main__':
    verify_continuous()
