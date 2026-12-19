# Hessian-damped inertial dynamics under integrated errors

Numerical experiments for *Time Complexity of Hessian-Damped Inertial Neurodynamic Approach for Nonconvex Optimization Under Integrated Errors*.

The experiments compare a Hessian-damped inertial flow (DIN) with the heavy-ball flow (HB). Both methods use the same rule for averaging positions. The main residual is the smallest true gradient norm at an averaged position over the observation interval. The endpoint check evaluates the same gradient only at the final time.

## Quick start

Extract the entire project to a writable folder. From the folder containing `reproduce.py`, use a separate CPython 3.11 environment. This revision was tested on Windows with CPython 3.11.18, NumPy 1.24.4, SciPy 1.10.1, pandas 2.0.3 and Matplotlib 3.7.5. The Windows setup below pins the tested transitive dependencies as well. On other platforms install the four direct dependencies from requirements.txt.

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-py311.txt
.\.venv\Scripts\python.exe reproduce.py
```

Linux or macOS

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

Use the same environment for every command below. On Windows, replace `python` with `.\.venv\Scripts\python.exe` if the environment is not active. Leave assertions enabled. The scripts read local data and write results relative to this project. No GPU or external data download is required after installation.

## What the first run checks

`python reproduce.py` starts with an empty temporary workspace and validates every CSV batch from `round2/batches.zip`. It recomputes the discrete trajectories and threshold crossings, refits the last four horizons of the constructed instances, checks the friction choices and summarizes the stored continuous trajectories. It regenerates the figures from the underlying data.

The `results` directory should contain Scheme 1, Figures 1–5 and S1–S7 in PDF, plus five comparison tables and the two pulse tables described below. The last check covers 280 paired ratios in 28 groups. In 16 groups, substituting the endpoint for the minimum changes which method has the smaller median paired ratio. The console prints a PASS message after the checks.

| Material | Source and interpretation |
| --- | --- |
| Scheme 1, Fig. 1, Fig. S2 | `round2/artwork.py`, `summarize.py` and `phase_regularity.py` draw the flow diagram and theoretical exponents. |
| Figs. 2–3 and S1 | `experiments/additions/complexity_20261030/results` contains sampled residuals, direct integration checks and evaluated bounds. The fits are in `results/tail_fits.csv`. |
| Fig. 4, Table 4 and Fig. S3 | `rastrigin20` and `coupled20` contain validation records, selected frictions and held-out runs for the two 100-dimensional objectives. The test counts are 10 and 20 starts per channel, respectively. |
| Figs. 5, S4–S5 | `round2` contains the response and waveform scripts. `results/wave_pairs.csv` and `results/wave_summary.csv` give the paired measurements and group summaries. |
| Figs. S6–S7 | `experiments/discrete_comparison.py` computes the scalar and planar iterates, averaged positions and first crossings at 1e-10. `results/discrete_costs.csv` gives costs. |
| Further checks | `sensitivity` contains averaging and endpoint comparisons. `results/original20.csv` summarizes the original 20-cycle runs. |

Channels F and R refer to an external force and an error in the reported gradient. In the coupled filenames `budget93_F.csv` and `budget93_G.csv`, the suffix labels a batch of starts. Read the `channel` column to identify the input. Figure 5 divides DIN by HB **within** each start and then takes the median. Table 4 reports separate method medians on a different set of starts.

## Reproduction modes

Run each command from the repository root with the same interpreter. Use the environment's Python executable on Windows. The driver runs solvers in a temporary copy, compares the new values against the published snapshots and copies successful outputs to `results/`. Full runs need additional temporary disk space. Use a smaller worker count if RAM is limited.

```sh
python -m unittest -v
python reproduce.py
python reproduce.py --replay --workers 3
python reproduce.py --full --workers 4
python reproduce.py --waves --workers 4
```

- The tests include deliberately inconsistent in-memory bounds, exponents, endpoint values and group labels. The stored data are left intact.
- The default path recomputes the 182 upper bounds from parameters and initial conditions, checks both JSON and CSV records, tests the 455 constructed cases and 12 ODE audits, and fits 16 slopes. Stored pass flags alone cannot certify the records.
- `--replay` reintegrates the held-out 20-cycle comparisons with the archived friction choices, including the coupled half-step check.
- `--full` also rebuilds the fixed and constructed families, the friction search and the 20-cycle test runs. It plots the regenerated records. Their copies are in `results/regenerated/`.
- `--waves` runs 102 batches (56 waveform, 36 resolution and 10 common-friction batches) and 56 independent tighter integrations. It also recalculates the cross-readout sensitivity. The terminal gradient is evaluated in the same solve as the minimum for each trajectory. All 158 batches and the readout records are exported. Combine `--full --waves` to run both suites.

Each batch uses ten initial points. The nine resolution settings use three trajectories per method and start, one per ODE tolerance and three search spacings per trajectory. The archive contains 2,300 rows. The `steps` column counts right-hand-side calls and `accepted` counts accepted integration steps. The pulse also reports preliminary calls as `setup_nfev`. Numerical checks compare the actual keys and rankings for each group. The reported 16 reversals are a regression reference.

## Rates and the averaging rule

In `hard_results.csv`, `s_theorem` is the optimal class exponent for the residual. With zero input it is `2(1+nu)/(4+3nu)`. In the forced experiments (nu = 1, p = 2) it is `min(4/7, 1/2 + rho)`. The time exponent is its reciprocal. `normalized_m` is `m_grid * T**s_theorem`. The chosen friction can give a different constructed-family exponent. `s_branch` refers to the individual platform or loop, and `s_envelope` to their maximum at the same horizon. `branch_scaled_m` and `envelope_scaled_m` scale each row by the corresponding power. The baseline envelope rate is `min(4/7, 3/7 + 2*rho)`. The reference lines use the exponents in the paper. The raw gradients and tail fits are computed separately.

The 20-cycle test uses the validation medians, with 93 candidates per method. The Rastrigin grids have 89 common entries and four additional entries per method. The selected values are unchanged on the common subset. For the coupled objective the 93 candidates are identical for both methods and channels. Use `coupled20/friction_check/budget93_choices.csv`. The files in `coupled20/exploratory/` preserve the earlier search for provenance and are excluded from the analysis. The 20-cycle comparisons use ten validation starts (1100–1109) and independent test starts (1400–1409 for Rastrigin, 1700–1709 and 1800–1809 for the coupled problem). The waveform study uses another ten starts (2400–2409).

Both methods use their selected friction as the rate of the exponential average. The common-rate comparison in `sensitivity/crossmean.csv` separates the trajectory and readout effects. The ranking depends on that choice. These trials measure particular start sets and inputs. The worst-case bounds follow from the analytical arguments in the paper.

## Pulse windows and precision

For the compact pulse the input is nonzero only between 0.45T and 0.75T. At T = 256 the boundaries are 115.2 and 192. `pulse_windows.csv` contains one record per objective, channel, start and method. The fields `m_pre`, `m_active` and `m_post` are minima over the closed intervals separated by these two boundaries. The corresponding times start with `t_`. The `stage` label assigns the first boundary to the prefix and the last boundary to the post-pulse window. `m` is the minimum over the entire horizon, and `end_m` is the endpoint. `pulse_summary.csv` takes the median of the ten paired DIN/HB ratios for each metric. The two tables are in `round2/checks/` and are reproduced in `results/`.

On Rastrigin the DIN minimum is reached very close to pulse onset. The full-horizon minimum cannot measure recovery time. For the external force and the reported-gradient error, the post-pulse median ratios are 0.00443 and 0.00569, respectively. Keep these separate from the full-horizon values in Figure 5.

For both methods an unforced prefix identifies the stationary branch. The pulse solve restarts at time zero, integrates displacement from this equilibrium and uses a sine difference identity to evaluate the gradient without subtracting order-one quantities at late times. The main and verification solves use relative tolerances 1e-10 and 1e-12, absolute tolerances 1e-30 and 1e-32, and maximum steps 0.5 and 0.25. The whole-interval grids use spacings 1/4 and 1/16. Each window also has a local search, refined to 1/256 and 1/512 in the first and last two time units, respectively for the two solves. Tests compare all five pulse metrics under both resolutions. In the fixed-objective study the filter integrates its numerator directly and scaled norms avoid late-time underflow. Small residuals are numerical estimates.

The inputs use a budget of 0.2 at rho = 0. For a sine carrier under the squared-sine window, the squared shape integrates to 5/32 at one cycle and 3/16 at integral counts of two or more over the unit interval. The seven waveform integrations use numerical quadrature and an independent Simpson check.

Solver hashes refer to UTF-8 source with LF line endings. The recorded maximum deviations in the article describe the archived run. Cross-platform validation uses tolerances for trajectory differences, budget discrepancies, and minimum-search accuracy. Check `verify_results.py` and `round2/check_outputs.py` for the individual tests.
