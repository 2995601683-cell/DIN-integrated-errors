"""Recompute the coupled-objective summaries from paired validation and test records."""
import os
from pathlib import Path
import argparse
from multiprocessing import Pool
import numpy as np
import pandas as pd
from compare import run

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"friction_check"
KEY = ["channel","method"]

def load(name):
    return pd.read_csv(DATA/("budget93_"+name+".csv"))

def check(replay):
    val = load("validation")
    assert set(val.seed)==set(range(1100,1110))
    assert len(val)==4*10*93 and not val.duplicated(KEY+["gamma","seed"]).any()
    grids = [tuple(sorted(g.gamma.unique())) for _,g in val.groupby(KEY)]
    assert len(set(grids))==1 and len(grids[0])==93
    scores = val.groupby(KEY+["gamma"],as_index=False).minimum.median()
    winners = scores.sort_values(KEY+["minimum","gamma"]).drop_duplicates(KEY)
    np.testing.assert_allclose(winners.gamma,load("choices").sort_values(KEY).gamma)
    result = []
    frames = []
    for label, first in (("F",1700),("G",1800),("Fhalf",1700)):
        df = load(label)
        assert set(df.seed)==set(range(first,first+10))
        assert len(df)==40 and not df.duplicated(KEY+["gamma","seed"]).any()
        assert np.isfinite(df.minimum).all() and (df.minimum>0).all()
        assert set(df.problem)=={"rank_one"} and set(df.dim)=={100} and set(df.wave)=={"line20"}
        subset = df.merge(winners[KEY+["gamma"]],on=KEY+["gamma"],validate="many_to_one")
        assert len(subset)==40
        if replay:
            jobs=[("rank_one","line20",100,r.channel,r.method,r.gamma,r.beta,
                   "fine" if label=="Fhalf" else "test",first)
                  for r in df.drop_duplicates(KEY+["gamma"]).itertuples()]
            with Pool(int(os.environ.get('DIN_WORKERS','4'))) as pool:
                actual=pd.DataFrame(row for rows in pool.map(run,jobs) for row in rows)
            keys=KEY+["gamma","seed"]
            a=actual.set_index(keys).sort_index(); b=df.set_index(keys).sort_index()
            assert a.index.equals(b.index)
            np.testing.assert_allclose(a.minimum,b.minimum,rtol=1e-5,atol=1e-15)
        if label=="Fhalf":
            keys=KEY+["gamma","seed"]
            np.testing.assert_allclose(df.set_index(keys).sort_index().minimum,
                                       load("F").set_index(keys).sort_index().minimum,rtol=1e-5,atol=1e-15)
        else:
            frames.append(df)
    both=pd.concat(frames,ignore_index=True)
    rule='selected'
    part=both.merge(winners[KEY+['gamma']],on=KEY+['gamma'])
    for channel,rows in part.groupby("channel"):
        paired=rows.pivot(index="seed",columns="method",values="minimum")
        assert len(paired)==20
        result.append(dict(channel=channel,rule=rule,HB=paired.HB.median(),DIN=paired.DIN.median(),
                           paired_ratio=(paired.DIN/paired.HB).median(),wins=int((paired.DIN<paired.HB).sum()),n=len(paired)))
    summary=pd.DataFrame(result)
    assert set(summary.channel)=={'F','R'} and (summary.n==20).all()
    summary.to_csv(ROOT/"confirmation_summary.csv",index=False)
    print(summary.to_string(index=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",action="store_true",help="Reintegrate both test batches and the half-step check")
    check(parser.parse_args().replay)
