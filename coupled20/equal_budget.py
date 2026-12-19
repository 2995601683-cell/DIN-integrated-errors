"""Equal 93-value search starting from the original common 33 frictions.

Bisect adjacent validation cells at all four winners. Candidate grids stay
identical for both channels and methods. Longer cells take priority when the
last round cannot accommodate every proposed value; ties use smaller gamma.
"""
from friction_check import ROOT,OUT,KEY,FAMILIES,integrates,score
from multiprocessing import Pool
import numpy as np
import pandas as pd
import json
import argparse

def main(cold):
    OUT.mkdir(exist_ok=True)
    spec=json.loads((ROOT/'boundary_protocol.json').read_text('utf-8-sig'))
    grid=sorted(spec['all_primary_candidates']+spec['extra_common'])
    assert len(set(grid))==len(grid)==33
    (OUT/'budget93_protocol.txt').write_text(__doc__+'\nValidation seeds 1100--1109; frozen test 1700--1709 and 1800--1809; half step on first batch.',encoding='utf8')
    # Reuse only integrations with identical objective, seeds and phase.
    if cold or not (OUT/'validation.csv').is_file():
        cache=pd.DataFrame(columns=['channel','method','seed','gamma','phase','minimum'])
    else:
        cache=pd.read_csv(OUT/'validation.csv')
        assert set(cache.seed)==set(range(1100,1110)) and set(cache.phase)=={'validation'}
    with Pool(6) as pool:
        rounds=[]
        while True:
            existing=set(cache.gamma)
            missing=[(c,m,g) for g in grid if g not in existing for c in ['F','R'] for m in FAMILIES]
            if missing:cache=pd.concat([cache,integrates(pool,missing,1100,'validation')],ignore_index=True)
            selected=cache.loc[cache.gamma.isin(grid)].copy()
            assert len(selected)==len(grid)*40 and not selected.duplicated(KEY+['seed','gamma']).any()
            winners=score(selected)
            rounds.append(winners.assign(n_candidates=len(grid)))
            if len(grid)==93:break
            proposals={}
            for g in sorted(set(winners.gamma)):
                i=grid.index(g)
                for j in [i-1,i+1]:
                    if 0<=j<len(grid):
                        mid=round((grid[j]+g)/2,12)
                        if mid not in grid:proposals[mid]=abs(grid[j]-g)
            ordered=sorted(proposals,key=lambda mid:(-round(proposals[mid],12),mid))
            assert ordered
            grid=sorted(grid+ordered[:93-len(grid)])
        selected.to_csv(OUT/'budget93_validation.csv',index=False)
        pd.concat(rounds,ignore_index=True).to_csv(OUT/'budget93_rounds.csv',index=False)
        winners.to_csv(OUT/'budget93_choices.csv',index=False)
        cases={(r.channel,r.method,r.gamma) for r in winners.itertuples()}
        for tag,first,phase in [('F',1700,'test'),('G',1800,'test'),('Fhalf',1700,'fine')]:
            obs=integrates(pool,sorted(cases),first,phase)
            obs.sort_values(KEY+['gamma','seed']).to_csv(OUT/('budget93_'+tag+'.csv'),index=False)
    print(winners.to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cold',action='store_true',help='Compute exactly the 93 selected grid points per method and channel from scratch.')
    main(ap.parse_args().cold)
