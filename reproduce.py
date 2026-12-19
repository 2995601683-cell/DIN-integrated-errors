"""Reproduce the numerical experiments in a fresh, self-contained workspace."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / 'experiments'
sys.path.insert(0, str(EXPERIMENTS))
import discrete_comparison as discrete

from verify_results import verify_continuous
import os
import tempfile
import shutil
import subprocess

def verify_discrete():
    records = EXPERIMENTS / 'discrete_results'
    with (records / 'first_hits.csv').open(newline='', encoding='utf-8') as f:
        hits = {(int(r['dimension']), r['method']): r for r in csv.DictReader(f)}
    keys = ('first_objective','first_distance_to_origin','first_current_gradient','first_min_average_gradient')
    for dim, (step, early, _, cap) in discrete.CASES.items():
        with gzip.open(records / f'traces_{dim}d.csv.gz','rt', newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))
        for method in discrete.METHODS:
            positions, averages, metrics = discrete.run(dim, step, cap, method)
            best = np.minimum.accumulate(metrics[:,3])
            actual = np.column_stack((np.arange(cap+1), positions, averages, metrics, best))
            recorded = np.array([r[1:] for r in rows[1:] if r[0] == method], dtype=float)
            np.testing.assert_allclose(actual, recorded, rtol=1e-8, atol=1e-14)
            row = hits[dim,method]
            for col, key in enumerate(keys):
                assert np.flatnonzero(metrics[:,col] <= 1e-10)[0] == int(row[key])
            np.testing.assert_allclose(np.min(positions[:early+1,-1]),float(row['min_last_coordinate_in_path_panel']))
    for method, expected in (('HB',34),('DIN',35),('GD',35)):
        metrics = discrete.run(1,1/6,800,method)[2]
        assert np.flatnonzero(metrics[:,3] <= 1e-10)[0] == expected
    print('Discrete trajectories, first hits and the scalar stepsize comparison passed')

def verify_damping_grid():
    table = EXPERIMENTS / 'discrete_results' / 'neighbourhood.csv'
    with table.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(case, gamma, beta) for case in (20, 21)
                for gamma in (1.9, 2.0, 2.1) for beta in (.055, .060, .065)}
    seen = set()
    for row in rows:
        case, gamma, beta = int(row['example']), float(row['gamma']), float(row['beta'])
        key = (case, gamma, beta)
        assert key in expected and key not in seen, key
        seen.add(key)
        dim = {20: 1, 21: 2}[case]
        step, _, _, cap = discrete.CASES[dim]
        for method in discrete.METHODS:
            metrics = discrete.run(dim, step, cap, method, gamma=gamma, din_beta=beta)[2]
            for column, name in ((0, 'f'), (3, 'gradient')):
                hit = int(np.flatnonzero(metrics[:, column] <= 1e-10)[0])
                assert hit == int(row[f'{name}_{method}']), (key, method, name, hit)
        for name in ('f', 'gradient'):
            din, hb, gd = (int(row[f'{name}_{method}']) for method in ('DIN', 'HB', 'GD'))
            assert din < hb < gd, (key, name)
    assert seen == expected
    print('All 18 damping-grid rows and 108 first-passage counts reproduced')

def execute(script, *args, cwd=ROOT):
    subprocess.run([sys.executable, str(script), *args], cwd=str(cwd), check=True)

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--waves',action='store_true',help='Recompute all waveform, precision and common-friction batches')
    parser.add_argument('--_workspace',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--full',action='store_true',help='Regenerate continuous data before verifying the records')
    parser.add_argument('--workers',type=int,default=4,help='Parallel workers for the independent suite')
    parser.add_argument('--replay',action='store_true',help='Reintegrate the held-out 20-cycle examples with the archived frictions')
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O to enable the numerical checks.')
    if args.workers<1:
        parser.error('--workers must be positive')
    if not args._workspace:
        # Generated records never overwrite the published baseline. Keep each run isolated.
        os.environ['DIN_WORKERS']=str(args.workers)
        os.environ['PYTHONDONTWRITEBYTECODE']='1'
        for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
            os.environ[key]='1'
        with tempfile.TemporaryDirectory(prefix='din-reproduction-') as tmp:
            dest=Path(tmp)
            for d in ('experiments','independent_results','coupled20','rastrigin20','round2','sensitivity'):
                shutil.copytree(ROOT/d,dest/d,ignore=shutil.ignore_patterns(
                    '__pycache__','records','figures','trajectories','*.tmp','*_progress.json'))
            for f in ROOT.glob('*.py'):
                shutil.copy2(f,dest/f.name)
            subprocess.run([sys.executable,'-u',str(dest/'reproduce.py'),'--_workspace',*sys.argv[1:]],
                           cwd=str(dest),check=True)
            from verify_results import compare_release
            compare_release(ROOT,dest,args.full,args.waves)
            shutil.copytree(dest/'results',ROOT/'results',dirs_exist_ok=True)
        print('PASS. Output directory:',ROOT/'results')
        sys.exit(0)
    if args.full:
        solvers=EXPERIMENTS/'additions'/'complexity_20261030'
        for script in ('run_fixed.py','run_hard_families.py','check_family_potentials.py'):
            extra=['--workers',str(args.workers)] if script=='run_hard_families.py' else []
            execute(script,*extra,cwd=solvers)
        execute('confirm_case.py','--reselect','--save','--workers',str(args.workers),cwd=ROOT/'rastrigin20')
        execute('equal_budget.py','--cold','--workers',str(args.workers),cwd=ROOT/'coupled20')

    if args.waves:
        execute('round2/run.py','--fresh','--workers',str(args.workers))
        execute('round2/check_outputs.py','--solve-only')
        execute('round2/records_io.py','check')
    else:
        execute('round2/records_io.py','unpack')
    (ROOT/'figures').mkdir(exist_ok=True)
    (ROOT/'independent_results').mkdir(exist_ok=True)
    execute('summarize.py')

    execute('phase_regularity.py')
    execute(EXPERIMENTS/'continuous_figures.py','--output',str(ROOT/'figures'))
    if args.replay and not args.full:
        execute('confirm_case.py','--workers',str(args.workers),cwd=ROOT/'rastrigin20')
        execute('verify.py','--replay',cwd=ROOT/'coupled20')

    execute('verify_choices.py',cwd=ROOT/'rastrigin20')
    execute('artwork.py',cwd=ROOT/'rastrigin20')
    execute('verify.py',cwd=ROOT/'coupled20')
    execute('figure.py',cwd=ROOT/'coupled20')
    verify_continuous()
    verify_discrete()
    verify_damping_grid()

    execute(EXPERIMENTS/'fixed_bounds_figure.py','--output',str(ROOT/'figures'))
    execute(EXPERIMENTS/'discrete_comparison.py')
    execute('sensitivity/original20.py')
    execute('round2/summarize.py')
    if args.waves:
        execute('sensitivity/endpoints.py','--from-batches')
        execute('sensitivity/crossmean.py')
    execute('round2/check_outputs.py')
    execute('round2/artwork.py')
    import pandas as pd
    pairs=pd.read_csv(ROOT/'round2/checks/wave_pairs.csv')
    groups=pd.read_csv(ROOT/'round2/checks/wave_summary.csv')
    assert len(pairs)==280 and len(groups)==28
    print('Terminal ranking changes:',int(groups.terminal_switch.sum()),'of',len(groups))
    paths=dict(Scheme_1='round2/figures/en/scheme',Fig_1='independent_results/phase',
               Fig_2='figures/complexity_friction_tail',Fig_3='figures/complexity_holder_regularity',
               Fig_4='rastrigin20/figures/en/Fig4_Rastrigin20',Fig_5='round2/figures/en/inputs',
               Fig_S1='figures/complexity_explicit_bounds_expanded',Fig_S2='figures/phase_regularity',
               Fig_S3='coupled20/figures/en/FigS3_Coupled20',Fig_S4='round2/figures/en/response',
               Fig_S5='round2/figures/en/outputs',Fig_S6='generated/discrete_comparison_1d',
               Fig_S7='generated/discrete_comparison_2d')
    folder=ROOT/'results'
    folder.mkdir(exist_ok=True)
    for tag,rel in paths.items():
        shutil.copyfile(ROOT/(rel+'.pdf'),folder/(tag+'.pdf'))
    for rel in ('independent_results/tail_fits.csv','independent_results/discrete_costs.csv',
                'sensitivity/original20.csv','round2/checks/wave_summary.csv','round2/checks/wave_pairs.csv'):
        shutil.copyfile(ROOT/rel,folder/Path(rel).name)
    for name in ('pulse_windows.csv','pulse_summary.csv'):
        shutil.copyfile(ROOT/'round2/checks'/name,folder/name)
    if args.full:
        for rel in ('experiments/additions/complexity_20261030/results','rastrigin20',
                    'coupled20/friction_check'):
            for path in (ROOT/rel).iterdir():
                if path.is_file() and path.name.endswith(('.csv','.csv.gz','.json')):
                    target=folder/'regenerated'/rel/path.name
                    target.parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(path,target)
    if args.waves:
        execute('round2/records_io.py','pack')
        shutil.copyfile(ROOT/'round2/batches.zip',folder/'batches.zip')
        for name in ('wave_raw.csv','crossmean.csv','crossmean_raw.csv'):
            shutil.copyfile(ROOT/'sensitivity'/name,folder/name)
    print('Verified 280 waveform pairs in 28 groups.')
