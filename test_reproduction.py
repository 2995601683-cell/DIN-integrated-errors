"""Regression and negative-control tests. Run python -m unittest -v."""
import json
import sys
import unittest
import zipfile
import numpy as np
import pandas as pd
from scipy.integrate import simpson

from input_budget import line_amplitude
from verify_results import BASE, ROOT, fixed_checks, hard_checks, verify_continuous

sys.path.insert(0,str(ROOT/'round2'))
from records_io import read, expected_batches
from check_outputs import validate_sources, validate_rankings
from pulse import best_in_window
sys.path.insert(0,str(BASE))
from run_hard_families import Family


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.fixed=json.loads((BASE/'results/fixed_results.json').read_text())
        self.hard=json.loads((BASE/'results/hard_results.json').read_text())

    def test_archive(self):
        verify_continuous()

    def test_bad_upper_bound_even_with_passing_flags(self):
        self.fixed['rows'][0]['upper']=0.
        with self.assertRaises((AssertionError,ValueError)):
            fixed_checks(self.fixed)

    def test_omitted_case(self):
        self.fixed['rows'].pop()
        with self.assertRaises(ValueError):
            fixed_checks(self.fixed)

    def test_fitted_slope(self):
        self.fixed['slopes'][0]['s_observed']+=.1
        with self.assertRaises(AssertionError):
            fixed_checks(self.fixed)

    def test_exponent_and_normalization(self):
        for nu,s in [(0,.5),(.5,6/11),(1,4/7)]:
            self.assertAlmostEqual(Family('unforced',256.,nu=nu).s,s)
        example=Family('loop',256.,rho=0.,schedule='baseline')
        self.assertAlmostEqual(example.s,.5)
        self.assertAlmostEqual(example.s_envelope,3/7)
        r=next(r for r in self.hard['rows'] if r['kind']=='unforced' and r['nu']==1)
        for name in ('s_theorem','normalized_m'):
            old=r[name]
            r[name]=.5 if name=='s_theorem' else r['m_grid']*r['T']**.5
            with self.assertRaises(AssertionError):
                hard_checks(self.hard)
            r[name]=old

    def test_change_in_hard_budget(self):
        self.hard['audits'][0]['report_full_norm']=2.
        with self.assertRaises(ValueError):
            hard_checks(self.hard)

    def test_integer_cycle_budgets(self):
        u=np.linspace(0,1,32769)
        for n in (1,2,5,10,20,40):
            amp=line_amplitude(n,256,.2)
            signal=amp*np.sin(np.pi*u)**2*np.sin(2*np.pi*n*u)
            self.assertAlmostEqual(np.sqrt(256*simpson(signal**2,x=u)),.2,places=12)
        with self.assertRaises(ValueError):
            line_amplitude(0,256,.2)

    def test_wrong_terminal_value(self):
        data=pd.read_csv(ROOT/'sensitivity/wave_raw.csv',dtype={'wave':str})
        broken=data.copy()
        broken.loc[0,'end_m']*=2.
        with self.assertRaises(AssertionError):
            validate_sources(broken,data)

    def test_equal_count_different_groups(self):
        folder=ROOT/'round2/checks'
        out=pd.read_csv(folder/'wave_summary.csv')
        pairs=pd.read_csv(folder/'wave_pairs.csv')
        a=out.terminal_switch_tight.idxmax()
        b=out.terminal_switch_tight.idxmin()
        out.loc[[a,b],'terminal_switch_tight']=[False,True]
        with self.assertRaises(ValueError):
            validate_rankings(pairs,out)

    def test_pulse_window(self):
        def norm(t,i):
            return np.minimum((t-115.74)**2+1e-7,(t-116.155)**2+1e-8)
        m,t=best_in_window(norm,0,115.2,192.,.25)
        self.assertAlmostEqual(t,116.155,places=7)
        self.assertAlmostEqual(m,1e-8,places=12)

    def test_batch_members_and_windows(self):
        with zipfile.ZipFile(ROOT/'round2/batches.zip') as z:
            cases=expected_batches()
            self.assertCountEqual(z.namelist(),list(cases))
            for name,case in cases.items():
                frame=read(z.read(name),case)
                if case[3]=='pulse':
                    self.assertTrue(frame['t_post'].between(192.,256.).all())
                    self.assertTrue((frame.m_post>=frame.m).all())


if __name__=='__main__':
    unittest.main()
