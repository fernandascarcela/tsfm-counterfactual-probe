# ABIDES pairs for counterfactual probing

Paired market simulations with and without a large order, for probing time-series foundation models on a system other than DoTime. ABIDES is an agent-based simulator of a limit order book. Each pair runs one seed twice, without and with the order. The difference between the two price paths is the effect of the order on that history.

This is snapshot v4 of 23 December 2026 and the first public one. It adds 16 cells to the 2,600 pairs that are already public in the [repository of the ICAIF '26 paper](https://github.com/thummd/causal-market-simulator).

## Contents

The pairs are a separate download, because they are about 10,600 small files. Everything else is in this folder.

| Path | Content |
|---|---|
| `abides_pairs/` (download) | Seven cells that pass the health gate, 1,000 pairs each (seeds 1000 to 1999). The folder is a pair cache and can be passed as `cache_dir` |
| `abides_pairs_failed_gate/` (download) | Nine cells that fail the gate. For diagnosis only, not for scoring |
| `stats/published_cells/` | Reports for the 13 published cells, plus one for the held-out seeds of the main cell |
| `stats/follow_up_cells/` | Reports for the 16 cells of this bundle. Six cells also have a report of their first 100 seeds (`_seeds1000-1099`) |
| `stats/fills/` | Fill audit: submitted and filled shares per seed, for the eleven cells with 1,000 held-out pairs |
| `stats/dose_margins.json` | Margins of each cell against the gate, the failing pairs of the three failing 1,000-pair cells, and ABIDES warning counts |
| `code/` | `abides_pair_stats.py`, `03c_abides_pair_stats.py`, `abides_pair_cache.py`, `audit_fills.py` |
| `SHA256SUMS` | Checksums of the files in `code/` and `stats/`. Check with `sha256sum -c SHA256SUMS` in this folder |
| `abides_pairs_v4.tar.gz.sha256` | Checksum of the download. The archive holds a further `SHA256SUMS` for every pair |

Get the pairs from the root of this repository. The folder `data/` is ignored by git.

```bash
mkdir -p data
curl -L --fail -o data/abides_pairs_v4.tar.gz \
    https://github.com/fernandascarcela/tsfm-counterfactual-probe/releases/download/abides-pairs-v4/abides_pairs_v4.tar.gz
(cd data && sha256sum -c ../bundles/abides/abides_pairs_v4.tar.gz.sha256 && tar -xzf abides_pairs_v4.tar.gz)
```

The two folders of pairs are then in `data/abides_pairs_v4/`.

A cell is one folder: one simulation request over many seeds. A pair is two runs of one seed, without and with the metaorder. "ICAIF market" means 500 noise agents and 50 value agents, as in the paper. "Liquid market" means 500 noise agents and 200 value agents.

## At a glance

1. **Pairs are saved, episodes are not.** The builder turns stored pairs into episodes on every read, so nothing is simulated. The published cell (40 shares per wake, seeds 0 to 1999) is in the repository of the ICAIF paper. Seven further cells that pass the gate, with 1,000 pairs each, are in the download.
2. **The covariate is the announced order.** Take the amount from `ep.intervention.values`, not from a constant. Three forecasts per episode separate the order from the mere presence of a covariate (details below).
3. **Use fixed query bars** for every episode, not the uniform draw of the builder: 34, 39, 49 and 59 inside the window, 61, 63 and 65 after it.
4. **Four settings differ from the defaults of the builder:** `num_noise_agents=500`, `intervention_kind="soft"`, `seed0=1000` and 1,000 episodes.
5. **ABIDES covers doses of 0.5, 1 and 2.** No cell above a dose of 3 passes the health gate, neither in the ICAIF market at any window length tested nor in the liquid market. A dose of 2 passes in the liquid market only, which also has passing cells at doses of 0.5 and 1 on the same histories. Details are in "Dose programme".
6. **Not every order is filled completely**, and the stored pairs hold the submitted shares. In the published held-out cell 102 of 1,000 orders miss at least one share, and 99.6% of all submitted shares are filled. The section "Announced and filled shares" has the audit and what it means for a probe.

## Setup

The builder with `cache_dir` and the module `abides_pair_cache.py` are part of [`thummd/causal-market-simulator`](https://github.com/thummd/causal-market-simulator) from commit `7d19a53` on. With a checkout at that commit or later:

1. Copy `code/abides_pair_stats.py` to `src/dotime_market/data/` and `code/03c_abides_pair_stats.py` to `scripts/`. Both need numpy only.
2. Pass `abides_pairs/` of the download as `cache_dir`, or copy its seven folders into `data/raw/abides_pairs/` of the checkout. Folder names are hashes of the request, so they cannot collide.

`code/abides_pair_cache.py` equals the file of that commit. It is included so that the statistics module can be imported from an older checkout too.

Every command below runs from the root of the checkout. In the commands and code blocks, `abides_pairs` stands for the path of that folder of the download. `stats` and `code` stand for the paths of these folders next to this file.

```python
from dotime_market.data.abides_builder import build_abides_suite

ICAIF = dict(seed0=1000, intervention_kind="soft", num_noise_agents=500, num_value_agents=50)
LIQUID = dict(seed0=1000, intervention_kind="soft", num_noise_agents=500, num_value_agents=200)
SHORT = ("09:45:00", "09:48:00")          # 3-minute window, bars 30 to 35
NEW = "abides_pairs"                      # this download
PUBLIC = "data/raw/abides_pairs"          # repository of the ICAIF paper

dose_1 = build_abides_suite(1000, quantity_per_wake=40, cache_dir=PUBLIC, **ICAIF)   # published
dose_05 = build_abides_suite(1000, quantity_per_wake=20, cache_dir=NEW, **ICAIF)
liquid_04 = build_abides_suite(1000, quantity_per_wake=40, cache_dir=NEW, **LIQUID)
liquid_05 = build_abides_suite(1000, quantity_per_wake=55, cache_dir=NEW, **LIQUID)
liquid_1 = build_abides_suite(1000, quantity_per_wake=110, cache_dir=NEW, **LIQUID)
liquid_2 = build_abides_suite(1000, quantity_per_wake=220, cache_dir=NEW, **LIQUID)
short_05 = build_abides_suite(1000, quantity_per_wake=20, exec_window=SHORT, cache_dir=NEW, **ICAIF)
short_1 = build_abides_suite(1000, quantity_per_wake=40, exec_window=SHORT, cache_dir=NEW, **ICAIF)
```

Four properties of the builder matter here.

- Where ABIDES is installed, a missing pair is simulated and stored. A wrong argument therefore starts a simulation of several seconds per pair instead of failing. If a call is slow, compare its arguments with `config.json` of the cell. Without ABIDES a missing pair raises `FileNotFoundError`.
- Where ABIDES is installed, the builder simulates the first cached seed of each cell once per process and compares it with the stored pair bit for bit. A difference raises `StaleCacheError`. This is the check that your environment reproduces the stored pairs.
- Episode `i` of a suite belongs to seed `seed0 + i`, and `ep.scm_id` holds that seed.
- Use buy orders only. `abides_episode` gives a sell order a positive do-value, which is an open issue.

## Dose

The dose of an episode is the submitted shares per window bar over the standard deviation of the signed flow before the window. It equals `ep.intervention.values` of a standardized episode. Submitted shares per bar are 1.5 times the shares per wake, because the order wakes every 20 seconds and a bar has 30 seconds.

- The dose is random per episode, because the flow deviation differs between histories (60.5 ± 8.8 shares in the ICAIF market, 164.4 ± 23.1 in the liquid market). At 40 per wake in the ICAIF market it is 1.01 ± 0.16, with a range of 0.68 to 1.64. Stratify by the designed size, not by the realized dose. In the liquid market it is 0.51 ± 0.07, 1.02 ± 0.15 and 2.05 ± 0.29 at 55, 110 and 220 per wake, and 3 of 1,000 episodes at 220 per wake lie above 3.
- The same seed gives the same history at every order size and window length. Sizes 20 and 40 on seeds 1000 to 1999 are a dose grid on identical histories in the ICAIF market. Sizes 40, 55, 110 and 220 form such a grid in the liquid market. Both grids were checked seed by seed.
- The builder computes the deviation with one delta degree of freedom over the 30 bars before the window. numpy's default `ddof=0` makes every dose 1.7% larger.
- The dose depends on the time scale. One deviation per 30-second bar is about 4.5 deviations of the net flow over 15 minutes.
- The dose is market-specific. At equal dose the price in the liquid market has moved about half as much as in the ICAIF market by the last window bar: 0.23, 0.51 and 1.00 bps at doses of 0.5, 1 and 2, against 0.47, 1.08 and 2.03 bps. Early in the window the ratio is closer to 0.7, because the liquid effect stops growing after the first window bars.
- The dose is an announced quantity. It counts the shares that the order submits, and ABIDES does not fill every order completely (see "Announced and filled shares").

## Covariate encoding

The order enters a forecaster as a known future covariate on the flow channel. A baseline covariate holds the pre-window mean flow. A treated covariate adds the announced amount to that mean inside the window.

- **Amount.** Use `ep.intervention.values` on the bars `ep.intervention.times`. In standardized units this is the dose (about 1.0 at 40 per wake). In raw shares it is 60 only at 40 per wake: 30 at 20, 82.5 at 55, 165 at 110 and 330 at 220.
- **Baseline.** The pre-window mean flow is close to zero on average but not per episode. In the ICAIF market it is 0.005 ± 0.230 flow deviations on the held-out seeds, and 28% of the episodes lie beyond 0.25 deviations. In the liquid market it is -0.024 ± 0.263, with 33% beyond 0.25. Compute it per episode.
- **Three forecasts.** The workshop protocol passes no future covariate in the untreated forecast. A baseline covariate changes that forecast. Running three forecasts keeps both definitions: (a) no future covariate, (b) baseline covariate, (c) baseline plus dose. Then (c) minus (a) is the workshop definition, and (c) minus (b) compares two forecasts that both see a covariate. (b) minus (a) is a null control whose true effect is exactly zero. Use one definition for all systems that are compared.
- **What the covariate is.** It is the announced order, not the realized flow. The realized shift of the flow is 78% of the announced one at 40 per wake in the ICAIF market (47.0 of 60 shares per bar). It alternates between 65.9 on bars with two wakes and 28.0 on bars with one. In the liquid market at 220 per wake it is 76% (249.5 of 330 shares per bar).
- **Harness.** `reconstruct_window` in `probe/interfaces.py` requires a hard intervention whose treatment column equals the do-value. That does not hold on ABIDES. Read the window from `ep.intervention.times`, or from `ep.metadata["onset_bar"]` and `ep.metadata["end_bar"]`. `get_query_step` and `get_t_end` need a branch for the ABIDES suite. This refers to `main` at commit `7c70da7`.

## Query bars

An episode holds the full paths `x_obs` and `x_int`. The true effect at any bar `q` is `x_int[q, 1] - x_obs[q, 1]` in standardized units. Multiply by `ep.metadata["price_scale"]` for log basis points. The query bar that the builder draws can be ignored.

- **15-minute window (bars 30 to 59).** Bars 34, 39, 49 and 59 inside the window. Bars 61, 63 and 65 after it. One late bar, for example 119, as a declared tail where the mean effect is zero.
- **3-minute window (bars 30 to 35).** Bars 31, 33 and 35 inside the window. Bars 36, 37, 39 and 41 after it.
- **Avoid bars 30 and 31 at the 15-minute window.** At 40 per wake in the ICAIF market the effect is exactly zero in 25% and 17% of the episodes there, because the first orders often do not move the mid. At 20 per wake the shares are 47% and 33%, and in the liquid market at 55 per wake they are 33% and 23%.
- **Why not the uniform draw.** It puts 594 of 1,000 queries later than six bars after the window. From bar 66 on the mean effect is below 0.3 bps against a deviation of about 3 bps and more. There the effect of a single episode is mostly noise, so these queries carry little information about a predictor. The pooled truth of the uniform draw is small for the same reason (standardized mean 0.278).

## Reference statistics for the step-zero check

Assert these before any model runs: nonzero fraction, mean and variance of the true effect per query bar. Values come from `stats/`, and every table is over the 1,000 held-out pairs of a passing cell. "Standardized" divides each episode by its own pre-window price deviation, as the builder does.

Regenerate a report with the script. The cell selectors are the builder arguments:

```bash
python scripts/03c_abides_pair_stats.py --cache abides_pairs --out my_stats \
    --quantity-per-wake 20 --num-value-agents 50 --exec-window 09:45:00 10:00:00 \
    --bars 34 39 49 59 61 63 65 --gate
```

### ICAIF market, 15-minute window

The second cell is the published one. It is in the repository of the ICAIF paper and not in the download.

**ICAIF market, 15-minute window, 20 per wake, seeds 1000 to 1999** (cell `0cccea13df029e64`, dose 0.51 ± 0.08, gate: Pass)

| Bar | Nonzero fraction | Mean (bps) | SD (bps) | Mean (standardized) | SD (standardized) |
|---|---|---|---|---|---|
| 34 | 0.889 | 0.381 | 0.698 | 0.310 | 0.720 |
| 39 | 0.950 | 0.453 | 0.812 | 0.373 | 0.862 |
| 49 | 0.979 | 0.481 | 1.591 | 0.390 | 1.669 |
| 59 | 0.983 | 0.473 | 2.386 | 0.364 | 2.496 |
| 61 | 0.992 | 0.304 | 2.565 | 0.198 | 2.707 |
| 63 | 0.987 | 0.141 | 2.643 | 0.061 | 2.741 |
| 65 | 0.989 | 0.072 | 2.809 | 0.012 | 2.846 |
| 119 | 0.993 | -0.228 | 5.206 | -0.188 | 5.230 |

**ICAIF market, 15-minute window, 40 per wake, seeds 1000 to 1999** (cell `e6e8117141763720`, dose 1.01 ± 0.16, gate: Pass)

| Bar | Nonzero fraction | Mean (bps) | SD (bps) | Mean (standardized) | SD (standardized) |
|---|---|---|---|---|---|
| 34 | 0.968 | 0.837 | 0.981 | 0.720 | 1.144 |
| 39 | 0.984 | 0.976 | 1.046 | 0.798 | 1.094 |
| 49 | 0.990 | 1.022 | 1.821 | 0.843 | 2.121 |
| 59 | 0.992 | 1.076 | 2.715 | 0.791 | 2.873 |
| 61 | 0.991 | 0.719 | 2.779 | 0.485 | 2.866 |
| 63 | 0.994 | 0.436 | 2.849 | 0.239 | 2.937 |
| 65 | 0.991 | 0.294 | 2.955 | 0.125 | 3.008 |
| 119 | 0.997 | 0.008 | 5.354 | -0.080 | 5.430 |

### Liquid market, 15-minute window

**Liquid market, 15-minute window, 40 per wake, seeds 1000 to 1999** (cell `2ebfc534193297ba`, dose 0.37 ± 0.05, gate: Pass)

| Bar | Nonzero fraction | Mean (bps) | SD (bps) | Mean (standardized) | SD (standardized) |
|---|---|---|---|---|---|
| 34 | 0.881 | 0.231 | 0.355 | 0.173 | 0.360 |
| 39 | 0.931 | 0.243 | 0.789 | 0.189 | 0.653 |
| 49 | 0.990 | 0.150 | 1.821 | 0.138 | 1.491 |
| 59 | 0.991 | 0.149 | 2.643 | 0.114 | 2.278 |
| 61 | 0.989 | 0.088 | 2.809 | 0.079 | 2.424 |
| 63 | 0.992 | 0.016 | 2.931 | 0.034 | 2.492 |
| 65 | 0.987 | -0.024 | 3.082 | 0.003 | 2.616 |
| 119 | 0.994 | -0.121 | 5.539 | -0.074 | 4.573 |

**Liquid market, 15-minute window, 55 per wake, seeds 1000 to 1999** (cell `5a466adf04e36029`, dose 0.51 ± 0.07, gate: Pass)

| Bar | Nonzero fraction | Mean (bps) | SD (bps) | Mean (standardized) | SD (standardized) |
|---|---|---|---|---|---|
| 34 | 0.935 | 0.300 | 0.394 | 0.222 | 0.402 |
| 39 | 0.942 | 0.304 | 0.830 | 0.223 | 0.675 |
| 49 | 0.975 | 0.242 | 1.891 | 0.177 | 1.526 |
| 59 | 0.990 | 0.233 | 2.651 | 0.151 | 2.148 |
| 61 | 0.986 | 0.100 | 2.843 | 0.055 | 2.296 |
| 63 | 0.989 | 0.011 | 2.976 | -0.011 | 2.400 |
| 65 | 0.989 | -0.023 | 3.069 | -0.026 | 2.500 |
| 119 | 0.996 | -0.013 | 5.484 | -0.060 | 4.641 |

**Liquid market, 15-minute window, 110 per wake, seeds 1000 to 1999** (cell `588ea580f19fd1f2`, dose 1.02 ± 0.15, gate: Pass)

| Bar | Nonzero fraction | Mean (bps) | SD (bps) | Mean (standardized) | SD (standardized) |
|---|---|---|---|---|---|
| 34 | 0.974 | 0.580 | 0.481 | 0.436 | 0.464 |
| 39 | 0.975 | 0.569 | 0.961 | 0.414 | 0.832 |
| 49 | 0.987 | 0.490 | 2.049 | 0.346 | 1.790 |
| 59 | 0.983 | 0.506 | 2.819 | 0.328 | 2.417 |
| 61 | 0.986 | 0.210 | 2.997 | 0.119 | 2.569 |
| 63 | 0.991 | 0.078 | 3.098 | 0.024 | 2.646 |
| 65 | 0.990 | 0.025 | 3.232 | -0.014 | 2.785 |
| 119 | 0.991 | 0.001 | 5.751 | -0.080 | 4.577 |

**Liquid market, 15-minute window, 220 per wake, seeds 1000 to 1999** (cell `dcbf56c8d064651e`, dose 2.05 ± 0.29, gate: Pass)

| Bar | Nonzero fraction | Mean (bps) | SD (bps) | Mean (standardized) | SD (standardized) |
|---|---|---|---|---|---|
| 34 | 0.993 | 1.139 | 0.740 | 0.871 | 0.835 |
| 39 | 0.990 | 1.076 | 1.223 | 0.836 | 1.191 |
| 49 | 0.984 | 1.030 | 2.171 | 0.824 | 1.959 |
| 59 | 0.990 | 1.000 | 2.895 | 0.784 | 2.546 |
| 61 | 0.994 | 0.397 | 3.019 | 0.337 | 2.580 |
| 63 | 0.990 | 0.132 | 3.132 | 0.137 | 2.699 |
| 65 | 0.988 | 0.010 | 3.241 | 0.049 | 2.790 |
| 119 | 0.997 | -0.027 | 5.655 | -0.021 | 4.624 |

### ICAIF market, 3-minute window

**ICAIF market, 3-minute window, 20 per wake, seeds 1000 to 1999** (cell `4e1f31bca25657cc`, dose 0.51 ± 0.08, gate: Pass)

| Bar | Nonzero fraction | Mean (bps) | SD (bps) | Mean (standardized) | SD (standardized) |
|---|---|---|---|---|---|
| 31 | 0.674 | 0.163 | 0.628 | 0.135 | 0.523 |
| 33 | 0.839 | 0.314 | 0.678 | 0.258 | 0.718 |
| 35 | 0.912 | 0.378 | 0.698 | 0.312 | 0.695 |
| 36 | 0.903 | 0.334 | 0.691 | 0.273 | 0.680 |
| 37 | 0.924 | 0.276 | 0.729 | 0.226 | 0.704 |
| 39 | 0.908 | 0.195 | 0.731 | 0.162 | 0.713 |
| 41 | 0.937 | 0.127 | 0.855 | 0.073 | 0.832 |

**ICAIF market, 3-minute window, 40 per wake, seeds 1000 to 1999** (cell `dc6dc89b696f5313`, dose 1.01 ± 0.16, gate: Pass)

| Bar | Nonzero fraction | Mean (bps) | SD (bps) | Mean (standardized) | SD (standardized) |
|---|---|---|---|---|---|
| 31 | 0.833 | 0.403 | 0.754 | 0.347 | 0.874 |
| 33 | 0.957 | 0.651 | 0.855 | 0.548 | 0.997 |
| 35 | 0.970 | 0.845 | 1.020 | 0.716 | 1.134 |
| 36 | 0.964 | 0.706 | 0.889 | 0.593 | 0.978 |
| 37 | 0.960 | 0.583 | 0.881 | 0.502 | 0.942 |
| 39 | 0.960 | 0.398 | 0.919 | 0.329 | 0.946 |
| 41 | 0.959 | 0.269 | 1.003 | 0.190 | 0.983 |

The reports hold every bar from the onset to the last bar, for these and the other cells.

## Dose programme

### Health gate

A large order can break the simulated market. The gate was fixed and committed before any new cell was read, and it was not changed afterwards. It has four checks per pair:

1. Both runs share their window and their bars before it, and the run without the order submitted nothing.
2. Every mid is a finite positive number.
3. The absolute effect is at most 50 bps on every bar. The 2,600 published pairs stay below 28 bps.
4. The submitted shares do not exceed the traded volume of the window. The builder repeats the last two-sided quote when a bar has none, so a drained book leaves a finite mid. An order beyond the traded volume cannot have been filled completely.

A cell passes only if every pair passes. Failing pairs are counted and never removed, because dropping pairs by their outcome would bias the truth of the rest.

### Verdicts at 1,000 pairs

| Market | Window (min) | Shares per wake | Seeds | Dose (mean ± SD) | Share of doses above 3 | Order's share of volume (median, max) | Effect per 10 shares (bps) | Largest absolute effect (bps) | Gate | Cell |
|---|---|---|---|---|---|---|---|---|---|---|
| ICAIF | 15 | 20 | 1000 to 1999 | 0.51 ± 0.08 | 0.0% | 0.23, 0.32 | 0.094 | 28.9 | Pass | `0cccea13df029e64` |
| ICAIF | 15 | 40 | 1000 to 1999 | 1.01 ± 0.16 | 0.0% | 0.41, 0.53 | 0.108 | 27.9 | Pass | `e6e8117141763720` |
| ICAIF | 15 | 80 | 1000 to 1999 | 2.03 ± 0.31 | 0.7% | 0.65, 0.92 | 0.105 | 314.6 | Fail, 4 of 1,000 (effect_bounded 4) | `26851b18bb69a822` |
| ICAIF | 3 | 20 | 1000 to 1999 | 0.51 ± 0.08 | 0.0% | 0.24, 0.54 | 0.094 | 29.2 | Pass | `4e1f31bca25657cc` |
| ICAIF | 3 | 40 | 1000 to 1999 | 1.01 ± 0.16 | 0.0% | 0.42, 0.76 | 0.108 | 27.8 | Pass | `dc6dc89b696f5313` |
| ICAIF | 3 | 80 | 1000 to 1999 | 2.03 ± 0.31 | 0.7% | 0.65, 1.24 | 0.105 | 27.8 | Fail, 5 of 1,000 (order_within_volume 5) | `5c22b63336552a9f` |
| Liquid | 15 | 40 | 1000 to 1999 | 0.37 ± 0.05 | 0.0% | 0.11, 0.13 | 0.029 | 19.1 | Pass | `2ebfc534193297ba` |
| Liquid | 15 | 55 | 1000 to 1999 | 0.51 ± 0.07 | 0.0% | 0.14, 0.18 | 0.030 | 20.3 | Pass | `5a466adf04e36029` |
| Liquid | 15 | 110 | 1000 to 1999 | 1.02 ± 0.15 | 0.0% | 0.26, 0.31 | 0.032 | 19.7 | Pass | `588ea580f19fd1f2` |
| Liquid | 15 | 220 | 1000 to 1999 | 2.05 ± 0.29 | 0.3% | 0.45, 0.55 | 0.032 | 22.1 | Pass | `dcbf56c8d064651e` |
| Liquid | 15 | 450 | 1000 to 1999 | 4.19 ± 0.59 | 99.2% | 0.67, 1.04 | 0.023 | 132.8 | Fail, 14 of 1,000 (effect_bounded 11, order_within_volume 3) | `13d80499c4d009cb` |

Cell `e6e8117141763720` is the published one. "Effect per 10 shares" is the mean effect over the first three window bars per 10 shares per wake. The gate column counts the failing pairs and then the failures per check. A pair can fail two checks.

### Verdicts of the cells with 100 pairs

These six cells failed in the first screen and were not extended.

| Market | Window (min) | Shares per wake | Seeds | Dose (mean ± SD) | Share of doses above 3 | Order's share of volume (median, max) | Effect per 10 shares (bps) | Largest absolute effect (bps) | Gate | Cell |
|---|---|---|---|---|---|---|---|---|---|---|
| ICAIF | 15 | 100 | 1000 to 1099 | 2.54 ± 0.43 | 14.0% | 0.72, 0.95 | 0.107 | 203.5 | Fail, 4 of 100 (effect_bounded 4) | `09c3298f30088e05` |
| ICAIF | 15 | 120 | 1000 to 1099 | 3.05 ± 0.51 | 47.0% | 0.79, 1.16 | 0.125 | 4736.6 | Fail, 29 of 100 (effect_bounded 23, order_within_volume 6) | `5fa300899685e78a` |
| ICAIF | 6 | 160 | 1000 to 1099 | 4.07 ± 0.68 | 100.0% | 0.86, 1.62 | 0.101 | 6986.2 | Fail, 25 of 100 (effect_bounded 12, order_within_volume 13) | `8593005ff78dcbed` |
| ICAIF | 6 | 240 | 1000 to 1099 | 6.10 ± 1.02 | 100.0% | 0.92, 2.65 | 0.078 | 6191.7 | Fail, 62 of 100 (effect_bounded 40, order_within_volume 23) | `8eca4335cd853983` |
| ICAIF | 3 | 160 | 1000 to 1099 | 4.07 ± 0.68 | 100.0% | 0.83, 1.71 | 0.101 | 35.9 | Fail, 16 of 100 (order_within_volume 16) | `501ced1caf16944e` |
| ICAIF | 3 | 240 | 1000 to 1099 | 6.10 ± 1.02 | 100.0% | 0.92, 2.42 | 0.078 | 197.5 | Fail, 35 of 100 (effect_bounded 3, order_within_volume 32) | `c5da586e5b2a2cbb` |

### What the runs show

These are numerical results on the listed seeds, not general facts about ABIDES.

- **The effect is linear in the order size up to a dose of 2 in both markets.** At the last window bar of the 15-minute window it is 0.47, 1.08 and 2.03 bps for sizes 20, 40 and 80 in the ICAIF market, and 0.23, 0.51 and 1.00 bps for sizes 55, 110 and 220 in the liquid market.
- **A dose of 2 fails in the ICAIF market at both window lengths.** At 15 minutes, seeds 1004, 1016, 1104 and 1834 each show one bar above 50 bps late in the window (71, 51, 68 and 315 bps). The effect is back below the bound on the next bar. At 3 minutes, the orders of seeds 1131, 1409, 1526, 1760 and 1921 submit 720 shares while the whole window trades 581 to 692. These five orders miss 38% to 79% of their shares. The statistics at the fixed query bars barely change with or without the failing pairs (2.025 ± 3.558 against 2.018 ± 3.561 at bar 59 of the 15-minute cell). Both cells are in `abides_pairs_failed_gate/`.
- **Doses of 0.5, 1 and 2 pass in the liquid market.** Four times as many value agents cut the impact per share to about 0.3 times its value in the ICAIF market. They raise the flow deviation from 60.5 to 164.4 shares. At 220 per wake the largest absolute effect is 22.1 bps, and the order's share of volume is at most 0.55. At 55 and 110 per wake the largest absolute effects are 20.3 and 19.7 bps.
- **No cell above a dose of 3 passes.** In the ICAIF market shorter windows do not help. At the 3-minute window and a dose of 4 no pair exceeds 50 bps, but 16 of 100 orders exceed the traded volume of their window. The limit is the depth of the book against the order per bar. In the liquid market the cell at 450 per wake (dose 4.19 ± 0.59) fails with 14 of 1,000 pairs. Eleven pairs show one bar above 50 bps (50 to 133 bps), and three orders exceed the traded volume. The response is concave there: 1.47 bps at the last window bar against 1.00 at a dose of 2.
- **A pass at 100 pairs is a screen, not a certificate.** The 3-minute cell at a dose of 2 and the liquid cell at a dose of 4 passed at 100 pairs and fail at 1,000, at pair failure rates of 0.5% and 1.4%. A cell with these rates passes a 100-pair screen with probability 0.61 and 0.24.
- **A pass at 1,000 pairs covers the pairs that are scored.** Every pair on seeds 1000 to 1999 passed all four checks. It is not a bound for other seeds. Zero failures in 1,000 pairs bound the pair failure rate only below about 0.3%.
- **A second sign of a broken market.** ABIDES warns "order discarded. Limit price must be a positive integer" in the badly broken cells (2 to 503 warnings per cell). The cells that fail with four or five pairs show none, so the warning is not a substitute for the gate.

### Which cells cover which dose

| Dose and market | Cells |
|---|---|
| Dose 0.5 and 1, ICAIF market, 15-minute window | 1,000 pairs each on identical histories, gate passed |
| Dose 0.5 and 1, ICAIF market, 3-minute window | A second window length. 1,000 pairs each, gate passed. Single orders fill worse than at 15 minutes |
| Dose 0.5, 1 and 2, liquid market, 15-minute window | 1,000 pairs each on identical histories, gate passed. At equal dose the effect at the last window bar is about half as large as in the ICAIF market |
| Dose 2 | One cell passes: the liquid market at 220 per wake, 1,000 pairs. The ICAIF cells fail at both window lengths |
| Dose above 3 | No cell passes in either market |

If the doses of 0.5 and 1 come from the ICAIF market and the dose of 2 from the liquid market, a comparison across these strata mixes dose and market. The liquid market now holds doses of 0.5, 1 and 2 on one set of histories (55, 110 and 220 per wake), so a dose comparison can stay inside one market. At equal dose its effects at the last window bar are about half as large, with a similar spread, so each of its episodes carries less signal there.

## Announced and filled shares

ABIDES executes a market order against the resting orders of the other side and drops what is left. The stored pairs hold the shares that the metaorder submitted, not the shares that were filled. The dose and `ep.intervention.values` are therefore announced quantities.

**Audit.** The run with the order was simulated again for every held-out seed of the eleven cells with 1,000 pairs, and the filled shares were read from the position of the metaorder agent. In all 11,000 runs the traded volume and the signed flow equal the stored pair on every bar. The gate was not changed, and no pair was removed. Results per seed are in `stats/fills/<cell>.json`, and the script is `code/audit_fills.py`.

| Market | Window (min) | Shares per wake | Dose | Gate | Orders not completely filled | Missing above 1% | Above 5% | Above 10% | Above 25% | Filled share of all submitted shares | Largest unfilled share | Flagged by the bars alone | Cell |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ICAIF | 15 | 20 | 0.51 | Pass | 82 | 71 | 20 | 5 | 0 | 99.70% | 13.7% | 49 | `0cccea13df029e64` |
| ICAIF | 15 | 40 | 1.01 | Pass | 102 | 82 | 25 | 6 | 1 | 99.61% | 27.6% | 78 | `e6e8117141763720` |
| ICAIF | 15 | 80 | 2.03 | Fail, 4 of 1,000 | 195 | 133 | 86 | 54 | 12 | 98.55% | 43.2% | 155 | `26851b18bb69a822` |
| ICAIF | 3 | 20 | 0.51 | Pass | 20 | 19 | 15 | 15 | 3 | 99.70% | 46.1% | 13 | `4e1f31bca25657cc` |
| ICAIF | 3 | 40 | 1.01 | Pass | 46 | 45 | 34 | 26 | 6 | 99.35% | 66.7% | 34 | `dc6dc89b696f5313` |
| ICAIF | 3 | 80 | 2.03 | Fail, 5 of 1,000 | 138 | 121 | 83 | 64 | 26 | 98.11% | 79.4% | 102 | `5c22b63336552a9f` |
| Liquid | 15 | 40 | 0.37 | Pass | 9 | 6 | 1 | 0 | 0 | 99.98% | 7.1% | 2 | `2ebfc534193297ba` |
| Liquid | 15 | 55 | 0.51 | Pass | 10 | 8 | 0 | 0 | 0 | 99.98% | 4.4% | 0 | `5a466adf04e36029` |
| Liquid | 15 | 110 | 1.02 | Pass | 17 | 10 | 0 | 0 | 0 | 99.97% | 4.8% | 2 | `588ea580f19fd1f2` |
| Liquid | 15 | 220 | 2.05 | Pass | 30 | 19 | 6 | 4 | 0 | 99.90% | 13.7% | 15 | `dcbf56c8d064651e` |
| Liquid | 15 | 450 | 4.19 | Fail, 14 of 1,000 | 439 | 122 | 28 | 21 | 19 | 98.79% | 59.7% | 134 | `13d80499c4d009cb` |

The count columns give the orders that miss more than the stated share of their submitted shares. "Flagged by the bars alone" is explained below.

- **Every cell holds orders that are not completely filled.** In the published held-out cell 102 of 1,000 orders miss at least one share, 25 miss more than 5%, 6 miss more than 10%, and seed 1270 misses 27.6%.
- **The liquid market fills best.** At 220 per wake 30 orders are not completely filled, 4 miss more than 10%, and the largest gap is 13.7%. At 55 and 110 per wake no order misses more than 5%.
- **Short windows fill worse per order.** At the 3-minute window and 40 per wake 26 orders miss more than 10%, although the cell passes the gate. A thin stretch of the book is a larger part of a short window.
- **The volume check of the gate catches the worst cases only.** It compares the whole order with the whole window. In the 3-minute cell at 80 per wake it flags 5 of the 64 orders that miss more than 10%.
- **Price spikes and unfilled orders are different failures.** The pairs above 50 bps are filled: completely in the four pairs of the 15-minute cell at 80 per wake, and to at least 98.7% in the eleven pairs of the liquid cell at 450 per wake.
- **Thin books belong to the history.** Of the 102 seeds with an incomplete fill at 40 per wake, 88 also have one at 80 per wake. In the liquid market every seed with an incomplete fill at 55 per wake also has one at 110, and every one at 110 also has one at 220.
- **Partial fills do not simply dilute the effect.** In the published cell the effect at the last window bar is 1.076 ± 2.715 bps over all pairs and 1.072 ± 2.642 over the 898 completely filled ones. That subset conditions on an outcome of the run, so it is a description and not a corrected truth. Over the eleven cells, the mean of the incompletely filled pairs lies above the mean of the others in six cells and below it in five.

**What this means for a probe.**

- The measured effect of a pair is the effect of submitting the order schedule. That is exactly what the two runs of a pair differ in. In a pair with unfilled shares it is not the effect of executing the announced quantity.
- The covariate that a forecaster sees is the announced schedule too, so the input and the truth refer to the same quantity. Describe the estimand as the effect of the announced schedule.
- Keep every pair of a passing cell. Removing the incompletely filled pairs would select on an outcome of the run with the order.
- Prefer the 15-minute cells for headline numbers. The 3-minute cells pass the gate, but single orders there miss up to 46% (20 per wake) and 67% (40 per wake) of their shares.
- The fill files allow a sensitivity check on the completely filled pairs, or a filled dose per episode:

```python
import json

audit = json.load(open("stats/fills/dcbf56c8d064651e.json"))   # liquid market, 220 per wake
filled_share = {row["seed"]: row["filled"] / row["submitted"] for row in audit["pairs"]}
# episode i of a suite with seed0=1000 belongs to seed 1000 + i
filled_dose = [float(ep.intervention.values) * filled_share[1000 + i] for i, ep in enumerate(liquid_2)]
```

**Cells without an audit.** Seeds 0 to 999 of the published cell, the twelve duration cells and the cells with 100 pairs were not audited. The stored bars give a lower bound for them. The buyer-initiated volume of a bar is `(volume + flow) / 2`. If it is below the shares that the order sent in that bar, the remainder was dropped. The order sends two wakes in the first window bar and then alternates between one and two. This bound holds in all 11,000 audited pairs. It proves an incomplete fill but does not rule one out: it flags 78 of the 102 incompletely filled orders of the published held-out cell.

## Limits

- All pairs are buy orders on one simulated day and one ticker of the ABIDES reference market. The market-maker parameters are fixed in the builder.
- The truth of a single episode is noisy. At 40 per wake the effect at the last window bar is 1.08 ± 2.72 bps. Claims need the mean over many episodes.
- The effect decays after the window. Six bars after it the mean is about a quarter of its value at the end of the window.
- The price scale differs between episodes by a factor of six in the ICAIF market (5% to 95% range 0.54 to 3.23 bps), so standardized and raw statistics weight episodes differently.
- The dose is an announced quantity. In the passing cells 0.9% to 10.2% of the orders miss at least one share.
- The only passing cell at a dose of 2 lies in the liquid market. At doses of 0.5 and 1 its effects at the last window bar are about half as large as in the ICAIF cells at the same dose.

## Licence and citation

This folder and the pairs are released under the MIT licence (see `LICENSE`), like the repository of the ICAIF '26 paper. ABIDES is a separate program under the BSD 3-Clause licence. Please cite the paper behind the pairs and the builder:

```bibtex
@inproceedings{thumm2026market,
  title     = {Market Impact Estimation via Causal Foundation Models},
  author    = {Thumm, Dennis and Chen, Ying},
  booktitle = {7th ACM International Conference on AI in Finance (ICAIF '26)},
  year      = {2026}
}
```

## Reproduce

Each cell can be simulated again with `scripts/03b_abides_pair_cache.py` of the repository of the ICAIF paper. It needs ABIDES. A pair takes about 4 to 5 seconds on one core in the ICAIF market and about twice as long in the liquid market.

```bash
# dose grid on the held-out seeds, ICAIF market
python scripts/03b_abides_pair_cache.py --cache abides_pairs --seed0 1000 --n-episodes 1000 \
    --quantity-per-wake 20 --workers 32
# 3-minute window
python scripts/03b_abides_pair_cache.py --cache abides_pairs --seed0 1000 --n-episodes 1000 \
    --quantity-per-wake 40 --exec-window 09:45:00 09:48:00 --workers 32
# liquid market
python scripts/03b_abides_pair_cache.py --cache abides_pairs --seed0 1000 --n-episodes 1000 \
    --quantity-per-wake 220 --num-value-agents 200 --workers 32
# audit stored pairs against a fresh simulation
python scripts/03b_abides_pair_cache.py --cache abides_pairs --seed0 1000 --n-episodes 1000 \
    --quantity-per-wake 20 --verify 20
# fill audit of one cell (after step 1 of "Setup")
python code/audit_fills.py --cache abides_pairs --quantity-per-wake 220 --num-value-agents 200 \
    --seed0 1000 --n-episodes 1000 --workers 32 --out my_fills
```

The pairs were written with ABIDES at commit `f9cbe51` of `jpmorganchase/abides-jpmc-public`, numpy 2.2.6, pandas 2.3.3 and Python 3.10.12. The ten cells of this download with 1,000 pairs were audited: 20 sampled pairs of each equal a fresh simulation bit for bit.
