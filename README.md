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

The `results` directory contains Scheme 1, Figures 1–5 and S1–S7 in PDF plus five CSV tables. The cycle-count comparison includes two objectives, two input channels and five cycle counts. Ten matched starting points per combination give 200 pairs in 20 groups. The default run prints PASS after all checks succeed.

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
- `--waves` runs 86 batches (40 cycle-count, 36 resolution and 10 common-friction batches) and 40 independent tighter integrations. It also recalculates the cross-readout sensitivity. The terminal gradient is evaluated in the same solve as the minimum for each trajectory. All 126 batches and the readout records are exported. Combine `--full --waves` to run both suites.

Each batch uses ten initial points. The nine resolution settings use three trajectories per method and start, one per ODE tolerance and three search spacings per trajectory. The archive contains 1,980 rows. The `steps` column counts right-hand-side calls and `accepted` counts accepted integration steps. Numerical checks compare the actual keys and rankings for each group. The reported 15 reversals are a regression reference.

## Rates and the averaging rule

In `hard_results.csv`, `s_theorem` is the optimal class exponent for the residual. With zero input it is `2(1+nu)/(4+3nu)`. In the forced experiments (nu = 1, p = 2) it is `min(4/7, 1/2 + rho)`. The time exponent is its reciprocal. `normalized_m` is `m_grid * T**s_theorem`. The chosen friction can give a different constructed-family exponent. `s_branch` refers to the individual platform or loop, and `s_envelope` to their maximum at the same horizon. `branch_scaled_m` and `envelope_scaled_m` scale each row by the corresponding power. The baseline envelope rate is `min(4/7, 3/7 + 2*rho)`. The reference lines use the exponents in the paper. The raw gradients and tail fits are computed separately.

The 20-cycle test uses the validation medians, with 93 candidates per method. The Rastrigin grids have 89 common entries and four additional entries per method. The selected values are unchanged on the common subset. For the coupled objective the 93 candidates are identical for both methods and channels. Use `coupled20/friction_check/budget93_choices.csv`. The files in `coupled20/exploratory/` preserve the earlier search for provenance and are excluded from the analysis. The 20-cycle comparisons use ten validation starts (1100–1109) and independent test starts (1400–1409 for Rastrigin, 1700–1709 and 1800–1809 for the coupled problem). The waveform study uses another ten starts (2400–2409).

Both methods use their selected friction as the rate of the exponential average. The common-rate comparison in `sensitivity/crossmean.csv` separates the trajectory and readout effects. The ranking depends on that choice. These trials measure particular start sets and inputs. The worst-case bounds follow from the analytical arguments in the paper.

## Cycle counts and precision

Figures 5 and S5 use 1, 5, 10, 20 and 40 cycles of a squared-sine-windowed sinusoid over the same horizon T = 256. We keep each method's friction at the value selected at 20 cycles. The direction and L² norm (0.2) are the same for all five signals. On the unit interval the squared signal shape integrates to 5/32 for one cycle and 3/16 for each of the four other counts. We normalize by quadrature and check the norm independently with Simpson's rule.

Each table entry is the median of ten within-start DIN/HB ratios. For the minimum over the horizon the ratio is below one in 18 of the 20 groups. For the terminal residual it is below one in three groups. The ordering changes in 15 groups. The two outputs are computed from the same trajectories.

DOP853 uses relative and absolute tolerances of 1e-10 and 1e-12 with a search spacing of 1/4. The independent check uses 1e-12 and 1e-14 with a spacing of 1/16. Each search refines sampled local minima and both endpoint cells. In the fixed-objective study the filter integrates its numerator directly and scaled norms avoid late-time underflow.

Solver hashes refer to UTF-8 source with LF line endings. The recorded maximum deviations in the article describe the archived run. Cross-platform validation uses tolerances for trajectory differences, budget discrepancies, and minimum-search accuracy. Check `verify_results.py` and `round2/check_outputs.py` for the individual tests.
