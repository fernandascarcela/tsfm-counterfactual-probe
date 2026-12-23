"""Effect statistics and a health gate for cached ABIDES seed-replay pairs.

A pair holds two runs of one seed, without and with the metaorder. Their difference is
the only measured counterfactual of the project, so numbers quoted from it should come
from one place. This module answers three questions about a cell, which is one cache
directory and therefore one simulation request over many seeds:

* What does the true effect look like per bar? These are the target statistics (nonzero
  fraction, mean and variance) that a run asserts before any model is called.
* How large is the order against the flow before the window? This is the dose.
* Did the simulated market still work while the order executed? This is the health gate.

Like ``abides_pair_cache`` it needs numpy and the standard library only, so it runs on a
machine that has neither torch nor the simulator. The price to pay is that the scaling
formulas of ``abides_builder.abides_episode`` are repeated here in numpy.
``tests/test_abides_pair_stats.py`` holds the two implementations together.

Sign convention: ``effect_log_bps`` is projected on the direction of the order, so a buy
order that lifts the price and a sell order that lowers it both have a positive effect.
The direction is read from the cache key (``metaorder_side``), not from the submitted
quantity, which the simulator counts as positive for both sides.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import abides_pair_cache as pair_cache

__all__ = [
    "GATE_CHECKS",
    "MAX_ABS_EFFECT_BPS",
    "cell_report",
    "cell_seeds",
    "differing_histories",
    "dose",
    "effect_log_bps",
    "health_gate",
    "iter_cells",
    "load_cell",
    "pair_failures",
    "pre_window_scales",
    "price_log_bps",
    "replay_query_bars",
    "shares_per_bar",
    "target_stats",
    "to_jsonable",
    "uniform_draw_report",
]

# Threshold of the effect check. The 2,600 pairs behind the published tables stay below
# 28 bps on every bar, and a market whose book was drained shows jumps of several
# hundred bps. 50 bps separates the two cases with room on both sides. The value was fixed
# on 2026-12-22, before any cell beyond those 2,600 pairs was looked at.
MAX_ABS_EFFECT_BPS = 50.0

# The checks of the gate, in the order in which reports list them.
GATE_CHECKS = (
    "seed_replay_intact",
    "mid_finite_positive",
    "effect_bounded",
    "order_within_volume",
)

_SEED_FILE = re.compile(r"seed_(-?\d+)\.npz")
_SIDES = {"BUY": 1.0, "SELL": -1.0}

Pair = tuple[int, dict, dict]


def _side_sign(side: str) -> float:
    """Translate the side of the metaorder into the sign of its direction.

    Args:
        side: ``"BUY"`` or ``"SELL"``, as stored in the cache key.

    Returns:
        ``1.0`` for a buy order and ``-1.0`` for a sell order.

    Raises:
        ValueError: If the side is neither of the two.
    """
    try:
        return _SIDES[side]
    except KeyError:
        raise ValueError(f"metaorder side must be 'BUY' or 'SELL', got {side!r}") from None


def price_log_bps(mid: np.ndarray) -> np.ndarray:
    """Express a mid-price path in log basis points relative to its first bar.

    Args:
        mid: Mid price per bar.

    Returns:
        ``1e4 * log(mid / mid[0])`` in float64, the price column of an ABIDES episode
        before standardization.

    Raises:
        IndexError: If the path is empty.
    """
    mid = np.asarray(mid, dtype=np.float64)
    return 1e4 * np.log(mid / mid[0])


def effect_log_bps(obs: dict, intv: dict, side: str = "BUY") -> np.ndarray:
    """Measure the true effect of the metaorder on the price, bar by bar.

    Args:
        obs: Binned run without the metaorder.
        intv: Binned run with the metaorder, same seed.
        side: Side of the metaorder, ``"BUY"`` or ``"SELL"``.

    Returns:
        The price path with the order minus the path without it, in log basis points and
        projected on the direction of the order. Zero before the onset of an intact pair.

    Raises:
        ValueError: If the side is unknown.
        KeyError: If a run has no ``mid`` field.
    """
    # Each run is referred to its own first bar, exactly as abides_episode builds the price
    # column. The two first bars are equal in an intact pair, so this is also the log ratio
    # of the two mids, but a broken pair must not be hidden by a shared reference.
    return _side_sign(side) * (price_log_bps(intv["mid"]) - price_log_bps(obs["mid"]))


def pre_window_scales(obs: dict) -> tuple[float, float]:
    """Compute the two scalers of a standardized episode from the bars before the onset.

    Args:
        obs: Binned run without the metaorder. The pre-window bars of both runs are equal
            in an intact pair, so one run is enough.

    Returns:
        ``(flow_scale, price_scale)``: the standard deviation of the signed flow per bar
        and of the price path in log basis points, over the bars before the onset.

    Raises:
        ValueError: If fewer than two bars precede the onset, so no deviation exists.
    """
    onset = int(obs["onset_bar"])
    if onset < 2:
        raise ValueError(f"need at least two bars before the onset to scale, got {onset}")
    # float32 and one delta degree of freedom, because abides_episode takes torch's
    # default .std() of a float32 tensor. In float64 the dose would differ from the
    # do-value that the models actually received in the seventh digit, and with numpy's
    # default (ddof=0) by 1.7 percent at 30 pre-window bars.
    flow = np.asarray(obs["flow"], dtype=np.float64).astype(np.float32)[:onset]
    price = price_log_bps(obs["mid"]).astype(np.float32)[:onset]
    # Same floor as abides_episode, so a flat pre-window path cannot divide by zero.
    return (max(float(np.std(flow, ddof=1)), 1e-6),
            max(float(np.std(price, ddof=1)), 1e-6))


def shares_per_bar(intv: dict) -> float:
    """Average the submitted shares over the bars of the execution window.

    Args:
        intv: Binned run with the metaorder.

    Returns:
        Submitted shares divided by the number of window bars, as
        ``abides_builder.run_metaorder_pair`` derives it.

    Raises:
        KeyError: If the run lacks the schedule fields.
    """
    n_exec_bars = max(int(intv["end_bar"]) - int(intv["onset_bar"]), 1)
    return int(intv["submitted"]) / n_exec_bars


def dose(obs: dict, intv: dict) -> float:
    """Express the order size in standard deviations of the flow before the window.

    Args:
        obs: Binned run without the metaorder.
        intv: Binned run with the metaorder, same seed.

    Returns:
        Submitted shares per window bar over the pre-window flow deviation. This is the
        magnitude of ``Episode.intervention.values`` in a standardized episode, and the
        distance between a covariate "pre-window mean plus order" and that mean.

    Raises:
        ValueError: If fewer than two bars precede the onset.
    """
    return shares_per_bar(intv) / pre_window_scales(obs)[0]


def target_stats(effects: np.ndarray, bars: Sequence[int]) -> dict:
    """Summarize the true effect at chosen query bars, across the pairs of a cell.

    Args:
        effects: Effect paths, one row per pair and one column per bar.
        bars: Bars to summarize.

    Returns:
        A dict with the ``bars``, the number of pairs ``n`` and three lists aligned with
        the bars: ``nonzero_fraction``, ``mean`` and ``variance``. The variance is the
        population variance (no degrees-of-freedom correction).

    Raises:
        ValueError: If there are no pairs, or a bar lies outside the paths.
    """
    effects = np.asarray(effects, dtype=np.float64)
    if effects.ndim != 2 or effects.shape[0] == 0:
        raise ValueError("target statistics need a (pairs, bars) array with at least one pair")
    bars = [int(b) for b in bars]
    bad = [b for b in bars if not 0 <= b < effects.shape[1]]
    if bad:
        raise ValueError(f"query bars {bad} lie outside the {effects.shape[1]} bars of the paths")
    at = effects[:, bars]
    return {
        "bars": bars,
        "n": int(effects.shape[0]),
        "nonzero_fraction": (at != 0).mean(axis=0).tolist(),
        "mean": at.mean(axis=0).tolist(),
        "variance": at.var(axis=0).tolist(),
    }


def _order_share_of_volume(intv: dict) -> float:
    """Relate the submitted shares to everything traded inside the window.

    Args:
        intv: Binned run with the metaorder.

    Returns:
        Submitted shares over the traded volume of the window bars. Infinite if nothing
        traded there.

    Raises:
        KeyError: If the run lacks the volume or schedule fields.
    """
    onset, end = int(intv["onset_bar"]), int(intv["end_bar"])
    traded = float(np.sum(np.asarray(intv["volume"], dtype=np.float64)[onset:end]))
    return int(intv["submitted"]) / traded if traded > 0 else float("inf")


def pair_failures(obs: dict, intv: dict, side: str = "BUY",
                  max_abs_effect_bps: float = MAX_ABS_EFFECT_BPS) -> list[str]:
    """Name the gate checks that one pair fails.

    Args:
        obs: Binned run without the metaorder.
        intv: Binned run with the metaorder, same seed.
        side: Side of the metaorder.
        max_abs_effect_bps: Largest absolute effect a working market may show on any bar.

    Returns:
        A subset of ``GATE_CHECKS``, empty for a healthy pair.

    Raises:
        ValueError: If the side is unknown.
        KeyError: If a run lacks one of the cached fields.
    """
    failed: list[str] = []
    onset, end = int(obs["onset_bar"]), int(obs["end_bar"])

    # The counterfactual is only a counterfactual if the two runs are one market up to the
    # first order. Bytes and not values, as in abides_pair_cache.differing_fields.
    same_schedule = (onset, end) == (int(intv["onset_bar"]), int(intv["end_bar"]))
    same_history = all(
        np.asarray(obs[name])[:onset].tobytes() == np.asarray(intv[name])[:onset].tobytes()
        for name in pair_cache.RUN_ARRAYS
    )
    if not (same_schedule and same_history and int(obs["submitted"]) == 0):
        failed.append("seed_replay_intact")

    mids = [np.asarray(run["mid"], dtype=np.float64) for run in (obs, intv)]
    if not all(np.all(np.isfinite(mid)) and np.all(mid > 0) for mid in mids):
        failed.append("mid_finite_positive")

    # Written as "not all within" so that a NaN effect fails instead of passing.
    with np.errstate(invalid="ignore", divide="ignore"):
        effect = effect_log_bps(obs, intv, side)
    if not np.all(np.abs(effect) <= max_abs_effect_bps):
        failed.append("effect_bounded")

    # _run_and_bin carries the last two-sided quote forward, so an emptied book leaves a
    # finite, frozen mid and the two checks above can both pass. What an emptied book
    # cannot do is fill the order: every executed share is part of the traded volume, so
    # submitted shares beyond the volume of the window were never executed.
    if _order_share_of_volume(intv) > 1.0:
        failed.append("order_within_volume")
    return failed


def health_gate(pairs: Iterable[Pair], side: str = "BUY",
                max_abs_effect_bps: float = MAX_ABS_EFFECT_BPS) -> dict:
    """Decide whether the market of a cell worked in every one of its pairs.

    A cell passes only if every pair passes every check. Failing pairs are counted and
    named, never removed: dropping pairs by their outcome would bias the measured effect
    of the pairs that remain.

    Args:
        pairs: ``(seed, obs, intv)`` for every pair of the cell.
        side: Side of the metaorder.
        max_abs_effect_bps: Threshold of the effect check.

    Returns:
        A dict with ``passed``, ``n_pairs``, ``failed_pairs``, the threshold, the seeds
        that fail each check under ``failures``, and the two extremes over the cell:
        ``largest_abs_effect_bps`` and ``largest_order_share_of_volume``.

    Raises:
        ValueError: If the cell is empty. A gate over nothing must not pass.
    """
    failures: dict[str, list[int]] = {name: [] for name in GATE_CHECKS}
    failed_seeds: set[int] = set()
    largest_effect, largest_share, n_pairs = 0.0, 0.0, 0
    for seed, obs, intv in pairs:
        n_pairs += 1
        for name in pair_failures(obs, intv, side, max_abs_effect_bps):
            failures[name].append(int(seed))
            failed_seeds.add(int(seed))
        with np.errstate(invalid="ignore", divide="ignore"):
            magnitude = np.abs(effect_log_bps(obs, intv, side))
        # nanmax of an all-NaN path warns and returns NaN. Such a pair already failed.
        if np.any(np.isfinite(magnitude)):
            largest_effect = max(largest_effect, float(np.nanmax(magnitude)))
        largest_share = max(largest_share, _order_share_of_volume(intv))
    if n_pairs == 0:
        raise ValueError("the health gate needs at least one pair")
    return {
        "passed": not failed_seeds,
        "n_pairs": n_pairs,
        "failed_pairs": len(failed_seeds),
        "max_abs_effect_bps": float(max_abs_effect_bps),
        "failures": failures,
        "largest_abs_effect_bps": largest_effect,
        "largest_order_share_of_volume": largest_share,
    }


def iter_cells(cache_dir: str | os.PathLike) -> Iterator[tuple[str, dict]]:
    """List the cells of a pair cache.

    Args:
        cache_dir: Root of the pair cache.

    Yields:
        ``(digest, key)`` per cell, in the order of the directory names. The key is the
        request that ``config.json`` spells out.

    Raises:
        FileNotFoundError: If the cache root does not exist.
        ValueError: If a ``config.json`` is unreadable, or does not hash to the name of
            its directory, which means the directory was renamed or the file was edited.
    """
    root = Path(cache_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"no ABIDES pair cache at {root}")
    for described in sorted(root.glob("*/config.json")):
        try:
            key = json.loads(described.read_text(encoding="utf-8"))["key"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"unreadable cell description {described}: {exc}") from exc
        digest = described.parent.name
        if pair_cache.key_digest(key) != digest:
            raise ValueError(
                f"{described} describes cell {pair_cache.key_digest(key)}, not {digest}. "
                "The directory was renamed or its config.json was edited."
            )
        yield digest, key


def cell_seeds(cache_dir: str | os.PathLike, key: dict) -> list[int]:
    """List the seeds that a cell holds.

    Args:
        cache_dir: Root of the pair cache.
        key: The request of the cell.

    Returns:
        The cached seeds in ascending order. Empty if the cell has no directory.

    Raises:
        TypeError: If the key cannot be canonicalized.
    """
    folder = pair_cache.entry_path(cache_dir, key, 0).parent
    matches = (_SEED_FILE.fullmatch(path.name) for path in folder.glob("seed_*.npz"))
    return sorted(int(match.group(1)) for match in matches if match)


def load_cell(cache_dir: str | os.PathLike, key: dict,
              seeds: Iterable[int] | None = None) -> list[Pair]:
    """Read pairs of one cell.

    Args:
        cache_dir: Root of the pair cache.
        key: The request of the cell.
        seeds: Seeds to read, or ``None`` for every cached seed of the cell.

    Returns:
        ``(seed, obs, intv)`` per pair, in ascending seed order.

    Raises:
        FileNotFoundError: If a requested seed is not cached.
        ValueError: If an entry is unreadable or belongs to another request.
    """
    wanted = cell_seeds(cache_dir, key) if seeds is None else sorted(int(s) for s in seeds)
    pairs: list[Pair] = []
    for seed in wanted:
        cached = pair_cache.load_pair(cache_dir, key, seed)
        if cached is None:
            raise FileNotFoundError(
                f"seed {seed} is not cached at {pair_cache.entry_path(cache_dir, key, seed)}")
        pairs.append((seed, cached[0], cached[1]))
    return pairs


def _summary(values: np.ndarray) -> dict:
    """Describe a sample by its location, spread and tails.

    Args:
        values: One value per pair.

    Returns:
        Mean, population standard deviation, extremes and seven percentiles.

    Raises:
        ValueError: If the sample is empty.
    """
    values = np.asarray(values, dtype=np.float64)
    levels = (1, 5, 25, 50, 75, 95, 99)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "percentiles": {str(level): float(np.percentile(values, level)) for level in levels},
    }


def cell_report(pairs: Sequence[Pair], key: dict, bars: Sequence[int] | None = None,
                max_abs_effect_bps: float = MAX_ABS_EFFECT_BPS) -> dict:
    """Assemble the statistics of one cell: gate, dose, diagnostics and target statistics.

    Args:
        pairs: ``(seed, obs, intv)`` for the pairs to describe.
        key: The request of the cell. It supplies the order size and the side.
        bars: Query bars of the target statistics, or ``None`` for every bar from the
            onset to the last bar.
        max_abs_effect_bps: Threshold of the effect check of the gate.

    Returns:
        A dict of plain Python values. Besides the gate verdict it holds the dose
        distribution with its shares below 1, from 1 to 3 and above 3, both scalers, the
        order's share of the traded volume, the realized shift of the flow relative to
        the submitted shares, the effect per 10 shares per wake over the first three
        window bars, the share of window bars whose mid did not move, and the target
        statistics in log basis points and in standardized units.

    Raises:
        ValueError: If there are no pairs, the pairs disagree on the bar grid or the
            window, or fewer than two bars precede the onset.
        KeyError: If the key lacks the order size or the side.
    """
    if not pairs:
        raise ValueError("a cell report needs at least one pair")
    side = key["config"]["metaorder_side"]
    quantity = int(key["quantity_per_wake"])
    seeds = [int(seed) for seed, _, _ in pairs]
    grids = {(len(obs["mid"]), int(obs["onset_bar"]), int(obs["end_bar"])) for _, obs, _ in pairs}
    if len(grids) != 1:
        raise ValueError(f"the pairs of one cell must share bars and window, got {sorted(grids)}")
    n_bars, onset, end = grids.pop()

    with np.errstate(invalid="ignore", divide="ignore"):
        effects = np.stack([effect_log_bps(obs, intv, side) for _, obs, intv in pairs])
    scales = np.array([pre_window_scales(obs) for _, obs, _ in pairs])
    per_bar = np.array([shares_per_bar(intv) for _, _, intv in pairs])
    doses = per_bar / scales[:, 0]
    shares = np.array([_order_share_of_volume(intv) for _, _, intv in pairs])
    shift = np.array([np.mean(np.asarray(intv["flow"])[onset:end] - np.asarray(obs["flow"])[onset:end])
                      for _, obs, intv in pairs])

    def frozen(run_index: int) -> float:
        """Share of window bars whose mid equals the mid of the bar before."""
        mids = np.stack([np.asarray(pair[run_index]["mid"]) for pair in pairs])
        return float(np.mean(mids[:, onset:end] == mids[:, onset - 1:end - 1]))

    query_bars = list(range(onset, n_bars)) if bars is None else [int(b) for b in bars]
    first = slice(onset, min(onset + 3, end))
    return {
        "digest": pair_cache.key_digest(key),
        "key": pair_cache.canonical(key),
        "n_pairs": len(pairs),
        "seed_min": min(seeds),
        "seed_max": max(seeds),
        "n_bars": n_bars,
        "onset_bar": onset,
        "end_bar": end,
        "quantity_per_wake": quantity,
        "shares_per_bar": float(per_bar.mean()),
        "gate": health_gate(pairs, side, max_abs_effect_bps),
        "dose": {
            **_summary(doses),
            "share_below_1": float(np.mean(doses < 1)),
            "share_1_to_3": float(np.mean((doses >= 1) & (doses <= 3))),
            "share_above_3": float(np.mean(doses > 3)),
        },
        "flow_scale": _summary(scales[:, 0]),
        "price_scale_bps": _summary(scales[:, 1]),
        "order_share_of_volume": _summary(shares),
        "realized_flow_shift_ratio": float(np.mean(shift / per_bar)),
        "effect_per_10_shares_first_3_bars": float(10.0 * np.mean(effects[:, first]) / quantity),
        "frozen_mid_fraction": {"without_order": frozen(1), "with_order": frozen(2)},
        "effect_log_bps": target_stats(effects, query_bars),
        "effect_standardized": target_stats(effects / scales[:, 1:2], query_bars),
    }


def differing_histories(first: Sequence[Pair], second: Sequence[Pair]) -> dict:
    """Compare the market without the order between two cells, seed by seed.

    Two order sizes at one seed are a dose grid on one history only if the market before
    the window is the same in both. The run without the order should even be the same on
    every bar, because it does not depend on the size of an order that is never sent.

    Args:
        first: ``(seed, obs, intv)`` pairs of one cell.
        second: Pairs of the other cell.

    Returns:
        A dict with the number of ``common_seeds``, the seeds held by one cell only
        (``only_first``, ``only_second``), the common seeds whose bars before the earlier
        of the two onsets differ (``pre_window_differs``), and the common seeds whose run
        without the order differs on any bar (``no_order_run_differs``).

    Raises:
        KeyError: If a run lacks one of the cached fields.
    """
    runs_a = {int(seed): obs for seed, obs, _ in first}
    runs_b = {int(seed): obs for seed, obs, _ in second}
    common = sorted(set(runs_a) & set(runs_b))
    pre, whole = [], []
    for seed in common:
        a, b = runs_a[seed], runs_b[seed]
        onset = min(int(a["onset_bar"]), int(b["onset_bar"]))
        if any(np.asarray(a[name])[:onset].tobytes() != np.asarray(b[name])[:onset].tobytes()
               for name in pair_cache.RUN_ARRAYS):
            pre.append(seed)
        if any(np.asarray(a[name]).tobytes() != np.asarray(b[name]).tobytes()
               for name in pair_cache.RUN_ARRAYS):
            whole.append(seed)
    return {
        "common_seeds": len(common),
        "only_first": sorted(set(runs_a) - set(runs_b)),
        "only_second": sorted(set(runs_b) - set(runs_a)),
        "pre_window_differs": pre,
        "no_order_run_differs": whole,
    }


def replay_query_bars(seed0: int, n_episodes: int, onset: int, n_bars: int,
                      n_queries: int = 1) -> np.ndarray:
    """Reproduce the query bars that ``build_abides_suite`` draws for a suite.

    Args:
        seed0: First seed of the suite, which also seeds its query stream.
        n_episodes: Number of episodes of the suite.
        onset: First bar of the execution window.
        n_bars: Number of bars per episode.
        n_queries: Query bars drawn per episode.

    Returns:
        An integer array of shape ``(n_episodes, n_queries)``.

    Raises:
        ValueError: If a count is not positive.
    """
    if n_episodes < 1 or n_queries < 1:
        raise ValueError("n_episodes and n_queries must be at least 1")
    # One stream, consumed in episode order, uniform from the onset to the last bar. This
    # mirrors abides_episode line for line, which a torch test checks against the builder.
    rng = np.random.RandomState(seed0)
    hi = max(onset + 1, n_bars - 1)
    return np.stack([rng.randint(onset, hi + 1, size=n_queries) for _ in range(n_episodes)])


def uniform_draw_report(pairs: Sequence[Pair], key: dict, seed0: int) -> dict:
    """Describe the true effect at the query bars of a uniform-draw suite.

    The published ABIDES numbers use one query per episode, drawn uniformly from the
    onset to the last bar. This report replays that draw for a suite that starts at
    ``seed0`` and splits the queries by where they fall.

    Args:
        pairs: ``(seed, obs, intv)`` for the consecutive seeds ``seed0, seed0 + 1, ...``.
        key: The request of the cell.
        seed0: First seed of the suite.

    Returns:
        A dict with the standardized mean over all queries (the ground truth that
        ``scripts/03_abides_study.py`` reports) and, per stratum, the number of queries
        and the mean and standard deviation of the effect in log basis points. The strata
        are the window, the first six bars after it, and everything later.

    Raises:
        ValueError: If the pairs are not the consecutive seeds from ``seed0``, or the
            cell is empty.
    """
    seeds = [int(seed) for seed, _, _ in pairs]
    if not seeds or seeds != list(range(seed0, seed0 + len(seeds))):
        raise ValueError(f"a uniform-draw suite needs the consecutive seeds from {seed0}")
    side = key["config"]["metaorder_side"]
    obs0 = pairs[0][1]
    onset, end, n_bars = int(obs0["onset_bar"]), int(obs0["end_bar"]), len(obs0["mid"])
    bars = replay_query_bars(seed0, len(pairs), onset, n_bars)[:, 0]
    effect = np.array([effect_log_bps(obs, intv, side)[bar]
                       for (_, obs, intv), bar in zip(pairs, bars)])
    standardized = effect / np.array([pre_window_scales(obs)[1] for _, obs, _ in pairs])
    strata = {
        "in_window": bars < end,
        "first_6_bars_after": (bars >= end) & (bars < end + 6),
        "later": bars >= end + 6,
    }
    return {
        "seed0": int(seed0),
        "n_queries": len(pairs),
        "standardized_mean": float(standardized.mean()),
        "strata": {
            name: {"n": int(mask.sum()),
                   "mean_bps": float(effect[mask].mean()) if mask.any() else None,
                   "sd_bps": float(effect[mask].std()) if mask.any() else None}
            for name, mask in strata.items()
        },
    }


def to_jsonable(value: Any) -> Any:
    """Make a report safe for strict JSON.

    Args:
        value: A report, or any nesting of dicts, lists and scalars.

    Returns:
        The same structure with numpy scalars turned into Python scalars and every
        non-finite number turned into ``None``, which strict JSON can hold.

    Raises:
        TypeError: If the value holds a type without a JSON form.
    """
    if isinstance(value, dict):
        return {str(name): to_jsonable(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return pair_cache.canonical(value)
