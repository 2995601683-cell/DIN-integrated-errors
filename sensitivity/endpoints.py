"""Collect the startwise minima and terminal residuals for the seven reported inputs."""
from pathlib import Path
import os,sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'round2'))
import run
def solve(case):
    run.ROOT=p
    run.solve(case,fresh=True)
if __name__=='__main__':
    source=p/'records'
    if '--from-batches' in sys.argv:
        source=p.parent/'round2/records'
    else:
        source.mkdir(exist_ok=True)
        cases=[c for c in run.cases() if c[0]=='A']
        with ProcessPoolExecutor(int(os.environ.get('DIN_WORKERS','4'))) as pool:
            list(pool.map(solve,cases))
    d=pd.concat([pd.read_csv(f,dtype={'wave':str},float_precision='round_trip')
                 for f in sorted(source.glob('case_A*.csv'))])
    if len(d)!=560:raise ValueError('incomplete endpoint data')
    d.to_csv(p/'wave_raw.csv',index=False)
    h=d.pivot(index=['obj','ch','wave','seed'],columns='beta',values=['m','end_m'])
    q=pd.DataFrame({c:h[c][.4]/h[c][0.] for c in ('m','end_m')}).groupby(level=[0,1,2]).median()
    assert len(q)==28 and len(h)==280
    a=pd.read_csv(p.parent/'round2/summaries/A.csv',dtype={'wave':str}).set_index(['obj','ch','wave'])
    print('Maximum relative discrepancy',abs(q.m/a.ratio-1).max())
    q['flip']=(q.m<1)!=(q.end_m<1)
    q.to_csv(p/'wave_metrics.csv')
