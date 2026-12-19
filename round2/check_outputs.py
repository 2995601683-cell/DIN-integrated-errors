"""Numerical controls for the paired waveform tests."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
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

def waveform_ratios(df):
    pair = df.pivot(index=['obj','ch','wave','seed'],columns='beta',values=['m','end_m'])
    assert len(pair)==280 and np.isfinite(pair).all().all() and (pair>0).all().all()
    ratios = pd.DataFrame({metric:pair[metric][.4]/pair[metric][0.] for metric in ('m','end_m')})
    return ratios

def audit():
    original = pd.read_csv(archive/'wave_raw.csv',dtype={'wave':str})
    new = records(checks/'records','check')
    assert np.allclose(new.norm,.2,atol=1e-14,rtol=0)
    keys = ['obj','ch','wave','seed','beta']
    base = records(root/'records','A')
    np.testing.assert_allclose(base.set_index(keys).m.sort_index(),original.set_index(keys).m.sort_index(),rtol=1e-10,atol=0)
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
    out.to_csv(checks/'wave_summary.csv')
    print('Changes among pairs and median rankings:',summary.change.sum(),((out.m<1)!=(out.m_tight<1)).sum())
    print('Changes on terminal scoring:',out.terminal_switch.sum(),out.terminal_switch_tight.sum())
    print(out.xs('pulse',level='wave'))
    print('Max. relative shift by shape:',(out.m_tight/out.m-1).abs().groupby(level='wave').max())
if __name__ == '__main__':
    if '--run' in sys.argv:
        (checks/'records').mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(rerun,jobs()))
    audit()
