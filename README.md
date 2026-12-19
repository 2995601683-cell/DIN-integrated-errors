# Hessian-damped inertial dynamics under integrated errors

Numerical experiments for *Time Complexity of Hessian-Damped Inertial Neurodynamic Approach for Nonconvex Optimization Under Integrated Errors*.

The experiments compare a Hessian-damped inertial flow (DIN) with the heavy-ball flow (HB). Both methods use the same rule for averaging positions. The main residual is the smallest true gradient norm at an averaged position over the observation interval. The endpoint check evaluates the same gradient only at the final time.

## Quick start

Extract the entire project to a writable folder. From the folder containing `reproduce.py`, use a separate CPython 3.10 environment. The package versions in `requirements.txt` also support CPython 3.8 and 3.11.

Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

Linux or macOS

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

Use the same environment for every command below. On Windows, replace `python` with `.\.venv\Scripts\python.exe` if the environment is not active. Leave assertions enabled. The scripts read local data and write results relative to this project. No GPU or external data download is required after installation.

## What the first run checks

`python reproduce.py` unpacks missing CSV batches from `round2/batches.zip`. It recomputes the discrete trajectories and threshold crossings, refits the last four horizons of the constructed instances, checks the friction choices and summarizes the stored continuous trajectories. It regenerates the figures from the underlying data.

The `results` directory should contain Scheme 1, Figures 1–5 and S1–S7 in PDF, plus five CSV files. The last check covers 280 paired ratios in 28 groups. In 16 groups, substituting the endpoint for the minimum changes which method has the smaller median paired ratio. The console prints a PASS message after the checks.

| Material | Source and interpretation |
| --- | --- |
| Scheme 1, Fig. 1, Fig. S2 | `round2/artwork.py`, `summarize.py` and `phase_regularity.py` draw the flow diagram and theoretical exponents. |
| Figs. 2–3 and S1 | `experiments/additions/complexity_20261030/results` contains sampled residuals, direct integration checks and evaluated bounds. The fits are in `results/tail_fits.csv`. |
| Fig. 4, Table 4 and Fig. S3 | `rastrigin20` and `coupled20` contain validation records, selected frictions and held-out runs for the two 100-dimensional objectives. The test counts are 10 and 20 starts per channel, respectively. |
| Figs. 5, S4–S5 | `round2` contains the response and waveform scripts. `results/wave_pairs.csv` and `results/wave_summary.csv` give the paired measurements and group summaries. |
| Figs. S6–S7 | `experiments/discrete_comparison.py` computes the scalar and planar iterates, averaged positions and first crossings at 1e-10. `results/discrete_costs.csv` gives costs. |
| Further checks | `sensitivity` contains averaging and endpoint comparisons. `results/original20.csv` summarizes the original 20-cycle runs. |

Channels F and R refer to an external force and an error in the reported gradient. In the coupled filenames `budget93_F.csv` and `budget93_G.csv`, the suffix labels a batch of starts. Read the `channel` column to identify the input. Figure 5 divides DIN by HB **within** each start and then takes the median. Table 4 reports separate method medians on a different set of starts.

## Repeat the integrations

Run the commands in a fresh working copy if you want to preserve the archived outputs. Some solvers replace their own records. Change `--workers` to suit the machine.

1. With `python reproduce.py --replay --workers 3`, repeat the held-out 20-cycle integrations with the saved friction choices, including the coupled half-step check. This also performs the quick checks.
2. With `python reproduce.py --full --workers 4`, recompute the fixed and constructed families and repeat validation and testing for the 20-cycle studies. This is more expensive. The independent waveform and sensitivity batches have separate commands below.
3. To recompute the waveform, resolution and common-friction checks, run the following after the quick start. The final command reads the newly written batches.

```sh
python round2/run.py --fresh --workers 4
python round2/summarize.py
python sensitivity/endpoints.py
python round2/check_outputs.py --run
python sensitivity/crossmean.py
python reproduce.py
```

The batch archive holds 56 waveform, 36 resolution and 10 fixed-friction batches, plus 56 higher-accuracy checks. Each batch uses ten starts. In the integration logs, `steps` counts right-hand-side evaluations and `accepted` counts accepted integration steps. The fixed waveform comparison uses the 20-cycle friction choices across all seven inputs at T = 256.

The numerical values depend on the solver tolerances and floating-point arithmetic. For comparisons close to zero, use the stored full-precision tables and the resolution checks. The fitted slopes describe the selected horizons. The worst-case bounds follow from the analytical arguments in the article.
