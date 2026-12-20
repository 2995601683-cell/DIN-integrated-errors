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


def waveform_ratios(df):
    pair = df.pivot(index=['obj','ch','wave','seed'],columns='beta',values=['m','end_m'])
    assert len(pair)==200 and np.isfinite(pair).all().all() and (pair>0).all().all()
    ratios = pd.DataFrame({metric:pair[metric][.4]/pair[metric][0.] for metric in ('m','end_m')})
    return ratios

def validate_rankings(summary,out):
    if ((summary.end_m<1)!=(summary.end_m_tight<1)).any():
        raise ValueError('Tighter tolerances changed an endpoint ranking')
    if summary.change.any() or (out.terminal_switch!=out.terminal_switch_tight).any():
        raise ValueError('Tighter tolerances changed a paired or group ranking')
    for key in ('m','end_m'):
        if ((out[key]<1)!=(out[key+'_tight']<1)).any():
            raise ValueError('Unstable ordering for '+key)
    if len(summary)!=200 or len(out)!=20:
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
    print('Changes among pairs and median rankings:',summary.change.sum(),((out.m<1)!=(out.m_tight<1)).sum())
    print('Changes on terminal scoring:',out.terminal_switch.sum(),out.terminal_switch_tight.sum())
    print('Max. relative shift by cycle count:',(out.m_tight/out.m-1).abs().groupby(level='wave').max())
if __name__ == '__main__':
    if '--run' in sys.argv or '--solve-only' in sys.argv:
        (checks/'records').mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(int(os.environ.get('DIN_WORKERS','4'))) as pool:
            list(pool.map(rerun,jobs()))
    if '--solve-only' not in sys.argv:
        audit()
