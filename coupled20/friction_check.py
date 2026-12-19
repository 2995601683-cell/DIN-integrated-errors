"""Equal-grid sensitivity test on the rank-one objective at 20 fixed-direction cycles."""
from compare import ROOT,run
from pathlib import Path
from multiprocessing import Pool
import json
import numpy as np
import pandas as pd

OUT=ROOT/'friction_check'
KEY=['channel','method']
FAMILIES={'DIN':.4,'HB':0.}
def integrates(pool,grid,first,phase):
    jobs=[('rank_one','line20',100,ch,m,g,FAMILIES[m],phase,first) for ch,m,g in grid]
    return pd.DataFrame(row for batch in pool.imap_unordered(run,jobs) for row in batch)
def score(frame):
    scores=frame.groupby(KEY+['gamma'],as_index=False).minimum.median()
    return scores.sort_values(KEY+['minimum','gamma']).drop_duplicates(KEY).reset_index(drop=True)
