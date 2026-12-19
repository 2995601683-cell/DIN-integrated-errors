"""Reintegrate the 20-cycle confirmation case, optionally reselecting friction."""
from compare import ROOT,run
import argparse
import json
from multiprocessing import Pool
import numpy as np
import pandas as pd

def main(reselect,workers,save):
    frozen=pd.read_csv(ROOT/'choices.csv')
    with Pool(workers) as pool:
        if reselect:
            grid=json.loads((ROOT/'grid.json').read_text(encoding='utf-8-sig'))
            common=set(grid['all_primary_candidates']+grid['extra_common']+[i/200 for i in range(60,121)])
            assert len(common)==89
            jobs=[('rastrigin','line20',100,ch,m,g,grid['beta'][m],'validation',1100)
                  for ch in ['F','R'] for m in ['HB','DIN'] for g in sorted(common|set(grid['extra_by_method'][m]))]
            assert len(jobs)==372
            val=pd.DataFrame(row for batch in pool.imap_unordered(run,jobs) for row in batch)
            scores=val.groupby(['channel','method','gamma'],as_index=False).minimum.median()
            for frame in [scores,scores[scores.gamma.isin(common)]]:
                chosen=frame.sort_values(['channel','method','minimum','gamma']).drop_duplicates(['channel','method'])
                assert np.allclose(chosen.gamma,frozen.sort_values(['channel','method']).gamma)
        jobs=[('rastrigin','line20',100,r.channel,r.method,r.gamma,r.beta,'test',1400)
              for r in frozen.itertuples()]
        actual=pd.DataFrame(row for group in pool.map(run,jobs) for row in group)
    keys=['channel','method','seed']
    recorded=pd.read_csv(ROOT/'confirmation.csv').set_index(keys).sort_index()
    actual=actual.set_index(keys).sort_index()
    assert actual.index.equals(recorded.index)
    np.testing.assert_allclose(actual.minimum,recorded.minimum,rtol=1e-5,atol=1e-15)
    frame=actual.minimum.unstack('method')
    wins=(frame.DIN<frame.HB).groupby(level='channel').sum()
    if save:
        if reselect:
            val.sort_values(keys+['gamma']).to_csv(ROOT/'validation93.csv.gz',index=False)
        actual.reset_index().to_csv(ROOT/'confirmation.csv',index=False)
    assert wins.to_dict()=={'F':10,'R':9}
    print('Confirmed 40 residuals on 10 paired starts per channel.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--reselect',action='store_true')
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--save',action='store_true',help='Write regenerated records in the working copy');args=ap.parse_args()
    main(args.reselect,args.workers,args.save)
