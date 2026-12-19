"""Check the frozen 20-cycle frictions against all Rastrigin validation residuals."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
GROUP = ["channel", "method"]


def main():
    rows = pd.read_csv(ROOT / "validation93.csv.gz", float_precision="round_trip")
    assert set(rows.wave) == {"line20"} and set(rows.seed) == set(range(1100, 1110))
    assert not rows.duplicated(GROUP + ["gamma", "seed"]).any()
    cells = rows.groupby(GROUP + ["gamma"]).minimum
    assert (cells.size() == 10).all()
    scores = cells.median().reset_index()
    assert len(scores) == 372 and (scores.groupby(GROUP).size() == 93).all()
    grids = [set(group.gamma) for _, group in scores.groupby(GROUP)]
    shared = set.intersection(*grids)
    assert len(shared) == 89
    frozen = pd.read_csv(ROOT / "choices.csv").set_index(GROUP).sort_index()
    for candidates in (scores, scores[scores.gamma.isin(shared)]):
        picked = candidates.sort_values(["minimum", "gamma"]).drop_duplicates(GROUP)
        picked = picked.set_index(GROUP).sort_index()
        assert picked.index.equals(frozen.index) and len(picked) == 4
        np.testing.assert_allclose(picked[["gamma", "minimum"]], frozen[["gamma", "minimum"]],
                                   rtol=1e-10, atol=0)
    print("Verified all four 20-cycle Rastrigin choices on the full and shared grids.")


if __name__ == "__main__":
    main()
