"""Numerical controls for the paired waveform tests."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import run
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
checks = root / 'checks'
archive = root.parent / 'sensitivity'

def rerun(case):
    run.ROOT = checks
    run.solve(case, fresh=True)

def jobs():
    for case in run.cases():
        group, obj, ch, wave, horizon, rho, beta, gamma, seed, n, tol, rule = case
        if group == 'A':
            yield ('check', obj, ch, wave, horizon, rho, beta, gamma, seed, n, 1e-12, rule)
def records(path, group):
    return pd.concat([pd.read_csv(f,dtype={'wave':str}) for f in sorted(path.glob('case_'+group+'_*.csv'))],ignore_index=True)

def validate_sources(base,original):
    keys=['obj','ch','wave','seed','beta']
    left,right=[a.set_index(keys).sort_index() for a in (base,original)]
    if not left.index.equals(right.index) or not left.index.is_unique:
        raise ValueError('Inconsistent waveform keys')
    for col in ['m','end_m','tmin','gamma','norm']:
        np.testing.assert_allclose(left[col],right[col],rtol=1e-10,atol=0,equal_nan=False)
    for col in ['m_pre','m_active','m_post','m_onset','t_pre','t_active','t_post']:
        x,y=[a.xs('pulse',level='wave')[col] for a in (left,right)]
        np.testing.assert_allclose(x,y,rtol=1e-10,atol=0,equal_nan=False)


def waveform_ratios(df):
    pair = df.pivot(index=['obj','ch','wave','seed'],columns='beta',values=['m','end_m'])
    assert len(pair)==280 and np.isfinite(pair).all().all() and (pair>0).all().all()
    ratios = pd.DataFrame({metric:pair[metric][.4]/pair[metric][0.] for metric in ('m','end_m')})
    return ratios

def validate_rankings(summary,out):
    if summary.change.any() or (out.terminal_switch!=out.terminal_switch_tight).any():
        raise ValueError('Tighter tolerances changed a paired or group ranking')
    for key in ('m','end_m'):
        if ((out[key]<1)!=(out[key+'_tight']<1)).any():
            raise ValueError('Unstable ordering for '+key)
    if len(summary)!=280 or len(out)!=28:
        raise ValueError('Incomplete set of comparisons')


def audit():
    original = pd.read_csv(archive/'wave_raw.csv',dtype={'wave':str})
    new = records(checks/'records','check')
    assert np.allclose(new.norm,.2,atol=1e-14,rtol=0)
    base = records(root/'records','A')
    validate_sources(base,original)
    old = waveform_ratios(original)
    tight = waveform_ratios(new)
    summary = old.join(tight,rsuffix='_tight',validate='one_to_one')
    assert not summary.isna().any().any()
    summary['change'] = (summary.m<1) != (summary.m_tight<1)
    summary.to_csv(checks/'wave_pairs.csv')
    groups = ['obj','ch','wave']
    out = summary.groupby(level=groups).median().drop(columns='change')
    out['paired_reversals'] = summary.groupby(level=groups).change.sum()
    out['terminal_switch'] = (out.m<1) != (out.end_m<1)
    out['terminal_switch_tight'] = (out.m_tight<1) != (out.end_m_tight<1)
    validate_rankings(summary,out)
    out.to_csv(checks/'wave_summary.csv')
    pulse=original[original.wave=='pulse'].copy()
    pulse['stage']=np.select([pulse.tmin<=pulse.onset,pulse.tmin>=pulse.withdrawal],
                            ['pre','post'],default='active')
    pulse.sort_values(['obj','ch','wave','seed','beta']).to_csv(checks/'pulse_windows.csv',index=False)
    def pulse_pairs(frame):
        cols=['m','m_pre','m_active','m_post','end_m']
        pair=frame[frame.wave=='pulse'].pivot(index=['obj','ch','seed'],columns='beta',values=cols)
        return pd.DataFrame({k:pair[k][.4]/pair[k][0.] for k in cols})
    pulse_main,pulse_tight=pulse_pairs(original),pulse_pairs(new)
    if not pulse_main.index.equals(pulse_tight.index):
        raise ValueError('Mismatched pulse keys')
    np.testing.assert_allclose(pulse_main,pulse_tight,rtol=5e-4,atol=0,equal_nan=False)
    pulse_main.groupby(level=[0,1]).median().to_csv(checks/'pulse_summary.csv')
    print('Changes among pairs and median rankings:',summary.change.sum(),((out.m<1)!=(out.m_tight<1)).sum())
    print('Changes on terminal scoring:',out.terminal_switch.sum(),out.terminal_switch_tight.sum())
    print(out.xs('pulse',level='wave'))
    print('Max. relative shift by shape:',(out.m_tight/out.m-1).abs().groupby(level='wave').max())
if __name__ == '__main__':
    if '--run' in sys.argv or '--solve-only' in sys.argv:
        (checks/'records').mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(int(os.environ.get('DIN_WORKERS','4'))) as pool:
            list(pool.map(rerun,jobs()))
    if '--solve-only' not in sys.argv:
        audit()
