# Tennessee Eastman pairs for counterfactual probing

Paired process simulations with and without a set-point step, for probing time-series foundation models on a system other than DoTime. The Tennessee Eastman process is a simulated chemical plant with a reactor, a separator and a stripper under automatic control (Downs and Vogel, 1993). A set-point is the level to which a controller steers a measured variable.

Each history is one run of the plant. Before the onset, the set-point of one control loop jumps to random levels. At the onset the run is copied. One copy keeps the last set-point, which gives the hold arm. The other copies move it to a do-value and keep it there. All copies see the same noise, so the difference between a dose arm and the hold arm is the effect of the step on that history.

This is version 1 of 23 December 2026. It has 500 histories in two loops with five doses each, so 2,500 pairs. A third loop, the stripper level, failed the validity check. It is included for diagnosis only.

## Contents

The pairs are a separate download of 54 MB. Everything else is in this folder.

| Path | Content |
|---|---|
| `reactor_temperature.npz`, `separator_level.npz` (download) | 250 histories per loop, with the hold arm, five dose arms and all 22 continuous measurements |
| `failed_gate/stripper_level.npz` (download) | The loop that failed the gate, in the same format. Not for scoring |
| `pilot/<loop>.npz` (download) | 20 further histories per loop on other seeds. They decided the queried rows and the outcomes to score. Use them for debugging, not for scoring |
| `code/tep_pairs.py` | Loader, gate, statistics and episodes. Needs numpy, and `dotime` for the episodes |
| `code/tep_simulate.py` | Generator. Needs the simulator as well |
| `stats/`, `stats/pilot/` | One report per loop: gate, effect statistics and reference regression |
| `stats/failed_gate/` | Verdict and failing pair of the stripper level loop |
| `tests/` | Tests of the loader, the gate, the generator and the download |
| `tep_pairs_v1.tar.gz.sha256` | Checksum of the download |

Get the pairs from the root of this repository. The folder `data/` is ignored by git.

```bash
mkdir -p data
curl -L --fail -o data/tep_pairs_v1.tar.gz \
    https://github.com/fernandascarcela/tsfm-counterfactual-probe/releases/download/tep-pairs-v1/tep_pairs_v1.tar.gz
(cd data && sha256sum -c ../bundles/tep/tep_pairs_v1.tar.gz.sha256 && tar -xzf tep_pairs_v1.tar.gz)
```

## Quick start

```python
import sys

sys.path.insert(0, "bundles/tep/code")
from probe.interfaces import run_episode
from tep_pairs import load_episodes

episodes = load_episodes("data/tep_pairs_v1")
for ep in episodes:
    result = run_episode(adapter, ep, "dot-Continuous-v1")  # any adapter of the probe
```

The episodes have the layout of dot-Continuous-v1, so the probe needs no change. Before `load_episodes` returns anything, it checks the gate, prints the target statistics and compares them with the published ones.

The default is both loops with four outcomes, five doses and three queried rows. That is 30,000 episodes. The arguments `loops`, `doses` and `window_rows` select another set. A loop that fails the gate raises an error.

## Design

| Item | Value |
|---|---|
| Loops | Reactor temperature and separator level. The stripper level had the same design and failed the gate |
| Row | 180 seconds |
| Context | 256 rows after one hour of burn-in. The set-point changes every 6 to 18 rows |
| Context levels | Uniform within 0.5 °C (reactor temperature) or 2 percentage points (levels) of the base set-point |
| Window | 24 rows. The do-value holds on all of them |
| Doses | 0.5, 1, 2, 4 and 8 on the same history |
| Direction | One per history. Half of the histories of a loop move above the context mean, half below |
| Queried rows | 2, 12 and 24, which is 6, 36 and 72 minutes after the onset |
| Plant | Base operating point, closed-loop control, no fault switched on |

**Dose.** The dose is the do-value minus the context mean of the set-point, divided by its context standard deviation (`ddof=0`). The contrast is between the do-value and the last set-point, because the hold arm keeps that level. `ep.metadata["step"]` holds this difference in context standard deviations.

**Range.** The set-points of a context lie within about 1.7 standard deviations of their mean. Doses of 2, 4 and 8 therefore ask for extrapolation.

## What an episode holds

| Column | Variable | Unit | Kind of outcome |
|---|---|---|---|
| 0 | Set-point | As column 1 | Treatment |
| 1 | Controlled variable of the loop | °C or percent | Tracking |
| 2 | Separator temperature | °C | Downstream |
| 3 | Separator cooling-water outlet temperature | °C | Downstream |
| 4 | Reactor pressure | kPa gauge | Downstream |

`x_obs` is the context followed by the hold arm, and `x_int` is the context followed by a dose arm. Every column is standardised by its own context mean and standard deviation. The window never enters the scaling. The set-point of a row is the one in force during the 180 seconds before the measurements of that row, so the first window row already shows a response. `ep.metadata` holds `loc`, `scale` and `unit` to return to physical units.

**Three forecasts.** A forecast without a future covariate (a) differs from a forecast that is told the set-point stays where it is (b). With `null_control=True` the loader adds one episode per history whose do-value is the held set-point. Its true effect is exactly zero. A dose episode gives (a) as `pred_p0` and the forecast at the do-value (c) as `pred_p1`. A null-control episode gives (a) and (b). The difference (c) minus (b) compares two forecasts that both see a covariate. The difference (b) minus (a) shows what the mere presence of a covariate does.

## Gate

The rules were fixed before the scored seeds were simulated. A loop passes only if every pair passes. Failing pairs are counted and never removed.

1. Both arms start from the same state at the onset.
2. The controller reports the do-value on every window row, and the last context level in the hold arm.
3. All values are finite.
4. No arm triggers the safety shutdown of the plant.
5. Both arms end on the same state of the random generator, so they consumed the same noise.
6. A second copy of the hold arm equals the first one bit for bit.

| Loop | Histories | Pairs | Failing pairs | Histories with steps above, below | Gate |
|---|---|---|---|---|---|
| Reactor temperature | 250 | 1,250 | 0 | 125, 125 | Pass |
| Separator level | 250 | 1,250 | 0 | 125, 125 | Pass |
| Stripper level | 250 | 1,250 | 1 | 125, 125 | **Fail** |

Twelve arms per loop were also run again from their seeds without any copy. All 36 equal the stored arms bit for bit.

### The loop that failed

One of the 1,250 pairs of the stripper level loop is not valid. In the history with seed 843517517, the downward step of dose 8 moves the set-point to 40.2 percent. Reactor pressure then rises until it passes 3,000 kPa, the safety limit of the plant. The plant shuts down 71 minutes after the onset, so the last window row does not exist. A run from the seed without any copy stops in the same row.

The rule excludes the whole loop. Dropping the pair alone would remove one of the strongest responses from the truth.

The shutdown is the extreme case of a wider change. Reactor pressure passes 2,900 kPa in 10 of the 125 downward arms of dose 8. No other arm of any loop exceeds 2,820 kPa. In the pilot, the pressure gain at row 24 for downward steps is +0.55 at dose 2, +0.55 at dose 4 and -1.10 at dose 8. The response changes its sign at a distance from the mean that no context reaches.

## What the context reveals about the effects

A linear reference shows how much a model can learn from the context alone. It fits a finite impulse response of 25 lags on the 256 context rows of the same history, with fixed ridge and smoothness penalties. It uses no training data and no information from the window.

Its error is a normalised root mean squared error (nRMSE). This is the error of the predicted effect divided by the error of predicting no effect. A value below 1 beats the prediction of no effect. Intervals are 95% bootstrap intervals over whole histories.

The pilot decided which outcomes to score. The rule was an interval below 1, both over all 24 window rows and over the three queried rows. All eight outcomes of the two loops meet it. The columns below use the queried rows.

| Loop | Outcome | Kind | Reference nRMSE, pilot | Reference nRMSE, scored pairs |
|---|---|---|---|---|
| Reactor temperature | Reactor temperature | Tracking | 0.26 [0.24, 0.27] | 0.25 [0.25, 0.26] |
| Reactor temperature | Separator temperature | Downstream | 0.13 [0.10, 0.15] | 0.18 [0.17, 0.20] |
| Reactor temperature | Separator cooling-water temperature | Downstream | 0.12 [0.09, 0.15] | 0.14 [0.13, 0.15] |
| Reactor temperature | Reactor pressure | Downstream | 0.42 [0.32, 0.51] | 0.66 [0.60, 0.73] |
| Separator level | Separator level | Tracking | 0.14 [0.09, 0.19] | 0.11 [0.10, 0.11] |
| Separator level | Separator temperature | Downstream | 0.28 [0.24, 0.31] | 0.29 [0.27, 0.30] |
| Separator level | Separator cooling-water temperature | Downstream | 0.30 [0.24, 0.34] | 0.29 [0.27, 0.30] |
| Separator level | Reactor pressure | Downstream | 0.48 [0.37, 0.60] | 0.58 [0.53, 0.62] |

The pilot rests on 20 histories, so its intervals are too narrow. The error for reactor pressure in the reactor temperature loop moved from 0.42 to 0.66. Compare models with the scored column.

The error by dose, on the scored pairs and the queried rows:

| Loop | Outcome | Dose 0.5 | Dose 1 | Dose 2 | Dose 4 | Dose 8 |
|---|---|---|---|---|---|---|
| Reactor temperature | Reactor temperature | 0.28 | 0.28 | 0.28 | 0.28 | 0.24 |
| Reactor temperature | Separator temperature | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 |
| Reactor temperature | Separator cooling-water temperature | 0.13 | 0.13 | 0.13 | 0.13 | 0.14 |
| Reactor temperature | Reactor pressure | 0.65 | 0.64 | 0.65 | 0.66 | 0.67 |
| Separator level | Separator level | 0.11 | 0.11 | 0.11 | 0.11 | 0.11 |
| Separator level | Separator temperature | 0.25 | 0.25 | 0.25 | 0.26 | 0.30 |
| Separator level | Separator cooling-water temperature | 0.22 | 0.22 | 0.23 | 0.25 | 0.30 |
| Separator level | Reactor pressure | 0.57 | 0.55 | 0.55 | 0.55 | 0.59 |

The error by queried row, pooled over the doses:

| Loop | Outcome | Row 2 | Row 12 | Row 24 |
|---|---|---|---|---|
| Reactor temperature | Reactor temperature | 0.65 | 0.08 | 0.06 |
| Reactor temperature | Separator temperature | 0.26 | 0.14 | 0.20 |
| Reactor temperature | Separator cooling-water temperature | 0.25 | 0.11 | 0.13 |
| Reactor temperature | Reactor pressure | 0.64 | 0.47 | 0.84 |
| Separator level | Separator level | 0.10 | 0.10 | 0.12 |
| Separator level | Separator temperature | 0.20 | 0.58 | 0.64 |
| Separator level | Separator cooling-water temperature | 0.27 | 2.06 | 1.26 |
| Separator level | Reactor pressure | 0.40 | 0.56 | 0.65 |

In the separator level loop, the cooling-water temperature responds with a short pulse. The effect is largest in rows 1 to 3, has the opposite sign in rows 5 to 7, and stays below a tenth of its peak from row 8 on. Its effect at rows 12 and 24 is close to zero, so its pooled error comes from row 2 alone. Report this outcome by row.

A tracking outcome follows the set-point because the controller makes it do so. A forecaster can score there by following the covariate. A downstream outcome needs the response of the plant.

## Reference statistics for the step-zero check

`load_episodes` asserts these numbers and the ones of the other queried rows before any model runs. The tables show the last queried row, 24. Effects are in context standard deviations of the outcome. A gain is the least-squares slope of the effect on the step. It is given for do-values above and below the context mean. Equal gains across doses mean a linear response. Between doses 0.5 and 8, 12 of the 16 gains change by less than 5%. The largest change is 25%, for the separator cooling-water temperature in the separator level loop when the do-value lies below the mean.

**Reactor temperature**

| Outcome | Dose | Nonzero fraction | Mean | Variance | Gain above | Gain below |
|---|---|---|---|---|---|---|
| Reactor temperature | 0.5 | 1.000 | -0.032 | 1.172 | +0.91 | +0.91 |
| Reactor temperature | 1 | 1.000 | -0.032 | 1.823 | +0.91 | +0.91 |
| Reactor temperature | 2 | 1.000 | -0.032 | 4.375 | +0.91 | +0.91 |
| Reactor temperature | 4 | 1.000 | -0.031 | 14.513 | +0.92 | +0.91 |
| Reactor temperature | 8 | 1.000 | +0.066 | 56.033 | +0.94 | +0.91 |
| Separator temperature | 0.5 | 1.000 | -0.037 | 1.941 | +1.16 | +1.17 |
| Separator temperature | 1 | 1.000 | -0.037 | 2.981 | +1.16 | +1.16 |
| Separator temperature | 2 | 1.000 | -0.041 | 7.092 | +1.16 | +1.16 |
| Separator temperature | 4 | 1.000 | -0.061 | 23.434 | +1.15 | +1.16 |
| Separator temperature | 8 | 1.000 | -0.047 | 90.359 | +1.17 | +1.17 |
| Separator cooling-water temperature | 0.5 | 1.000 | -0.035 | 1.734 | +1.11 | +1.11 |
| Separator cooling-water temperature | 1 | 1.000 | -0.033 | 2.676 | +1.11 | +1.10 |
| Separator cooling-water temperature | 2 | 1.000 | -0.032 | 6.379 | +1.10 | +1.10 |
| Separator cooling-water temperature | 4 | 1.000 | -0.038 | 21.049 | +1.10 | +1.10 |
| Separator cooling-water temperature | 8 | 1.000 | -0.006 | 80.696 | +1.11 | +1.10 |
| Reactor pressure | 0.5 | 1.000 | +0.016 | 0.506 | -0.59 | -0.59 |
| Reactor pressure | 1 | 1.000 | +0.015 | 0.781 | -0.59 | -0.59 |
| Reactor pressure | 2 | 1.000 | +0.015 | 1.853 | -0.58 | -0.58 |
| Reactor pressure | 4 | 1.000 | +0.022 | 6.083 | -0.58 | -0.58 |
| Reactor pressure | 8 | 1.000 | +0.004 | 23.917 | -0.59 | -0.59 |

**Separator level**

| Outcome | Dose | Nonzero fraction | Mean | Variance | Gain above | Gain below |
|---|---|---|---|---|---|---|
| Separator level | 0.5 | 1.000 | +0.051 | 0.752 | +0.72 | +0.71 |
| Separator level | 1 | 1.000 | +0.052 | 1.105 | +0.72 | +0.71 |
| Separator level | 2 | 1.000 | +0.054 | 2.590 | +0.72 | +0.71 |
| Separator level | 4 | 1.000 | +0.058 | 8.680 | +0.72 | +0.72 |
| Separator level | 8 | 1.000 | +0.066 | 33.250 | +0.72 | +0.72 |
| Separator temperature | 0.5 | 1.000 | -0.014 | 0.254 | -0.40 | -0.42 |
| Separator temperature | 1 | 1.000 | -0.015 | 0.372 | -0.40 | -0.42 |
| Separator temperature | 2 | 1.000 | -0.019 | 0.863 | -0.40 | -0.42 |
| Separator temperature | 4 | 1.000 | -0.035 | 2.865 | -0.41 | -0.41 |
| Separator temperature | 8 | 1.000 | -0.249 | 9.990 | -0.42 | -0.36 |
| Separator cooling-water temperature | 0.5 | 1.000 | -0.004 | 0.013 | -0.09 | -0.09 |
| Separator cooling-water temperature | 1 | 1.000 | -0.005 | 0.018 | -0.09 | -0.09 |
| Separator cooling-water temperature | 2 | 1.000 | -0.009 | 0.043 | -0.09 | -0.09 |
| Separator cooling-water temperature | 4 | 1.000 | -0.026 | 0.143 | -0.10 | -0.09 |
| Separator cooling-water temperature | 8 | 1.000 | -0.128 | 0.489 | -0.10 | -0.07 |
| Reactor pressure | 0.5 | 1.000 | +0.013 | 0.602 | +0.60 | +0.64 |
| Reactor pressure | 1 | 1.000 | +0.015 | 0.876 | +0.60 | +0.65 |
| Reactor pressure | 2 | 1.000 | +0.023 | 2.013 | +0.60 | +0.64 |
| Reactor pressure | 4 | 1.000 | +0.050 | 6.637 | +0.61 | +0.62 |
| Reactor pressure | 8 | 1.000 | +0.344 | 23.120 | +0.62 | +0.55 |

The root mean squared effect over the window, pooled over the doses:

| Loop | Outcome | Row 1 | Row 2 | Row 4 | Row 8 | Row 12 | Row 16 | Row 20 | Row 24 |
|---|---|---|---|---|---|---|---|---|---|
| Reactor temperature | Reactor temperature | 5.53 | 2.30 | 3.16 | 3.86 | 4.03 | 4.01 | 3.97 | 3.95 |
| Reactor temperature | Separator temperature | 0.67 | 1.61 | 3.23 | 3.96 | 4.51 | 4.81 | 4.97 | 5.02 |
| Reactor temperature | Separator cooling-water temperature | 0.79 | 1.80 | 3.25 | 3.39 | 4.06 | 4.38 | 4.63 | 4.74 |
| Reactor temperature | Reactor pressure | 0.38 | 1.35 | 1.53 | 2.44 | 2.84 | 2.91 | 2.75 | 2.57 |
| Separator level | Separator level | 2.21 | 3.28 | 3.62 | 2.95 | 3.09 | 3.04 | 3.04 | 3.05 |
| Separator level | Separator temperature | 1.74 | 5.40 | 3.18 | 0.19 | 1.21 | 1.28 | 1.56 | 1.70 |
| Separator level | Separator cooling-water temperature | 4.91 | 6.72 | 0.41 | 0.13 | 0.17 | 0.15 | 0.25 | 0.38 |
| Separator level | Reactor pressure | 0.65 | 1.80 | 0.37 | 1.56 | 1.76 | 2.24 | 2.48 | 2.58 |

## Limits

- This is one simulated plant at one operating point, without faults. The results are numerical evidence on the listed seeds.
- The gate covers the pairs that are scored. The plant can still shut down on other seeds or after longer windows.
- The set-points of the context are random, so there is no confounding. DoTime covers that case.
- Doses, rows and outcomes of one history share their noise. Resample whole histories in a bootstrap.
- The window has 24 rows. A model that generates its first output patch before it reads the do-value cannot react if that patch is longer. This holds for Toto-1.0, whose first patch has 64 steps (see the note in `run_probe.py`).
- The random generator of the simulator repeats after 2^30 draws for odd seeds. One history uses about 14 million draws, so stretches of the noise recur in other histories at other times.
- The outcomes include the measurement noise of the plant. It is the same in both arms and cancels in the effect.

## Reproduce

The simulator is the Python port `tep` 2.5.0 of the closed-loop code by Russell, Chiang and Braatz. It is not part of this folder. Its build needs a C compiler and no Fortran.

```bash
pip install "tep @ git+https://github.com/jkitchin/tennessee-eastman-profbraatz@9a6c8e5fcef4a2850778704e7793c87b0a187005"
cd bundles/tep/code
python tep_simulate.py --loop separator_level --split scored --histories 250 --workers 12 --out my_pairs
python tep_pairs.py --pairs my_pairs --out my_stats
```

One history takes about one minute on one core. A stopped run continues where it ended. The pairs were written with Python 3.12.15 and numpy 2.1.3 on Linux. Other platforms can differ in the last digits.

The tests run from the root of the repository. Those that need the simulator or the download are skipped without them.

```bash
python -m pytest bundles/tep/tests -q
```

## Licence and citation

This folder and the pairs are released under the MIT licence (see `LICENSE`). The simulator is a separate program under the permissive licence of the University of Illinois. Please cite the process and the closed-loop code:

```bibtex
@article{downs1993plant,
  title   = {A plant-wide industrial process control problem},
  author  = {Downs, J. J. and Vogel, E. F.},
  journal = {Computers \& Chemical Engineering},
  volume  = {17},
  number  = {3},
  pages   = {245--255},
  year    = {1993},
  doi     = {10.1016/0098-1354(93)80018-I}
}

@book{russell2000data,
  title     = {Data-driven Methods for Fault Detection and Diagnosis in Chemical Processes},
  author    = {Russell, Evan L. and Chiang, Leo H. and Braatz, Richard D.},
  publisher = {Springer},
  address   = {London},
  year      = {2000},
  doi       = {10.1007/978-1-4471-0409-4}
}
```
