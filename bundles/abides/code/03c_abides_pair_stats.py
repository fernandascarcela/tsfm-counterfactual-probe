#!/usr/bin/env python
"""Describe cached ABIDES seed-replay pairs: health gate, dose and target statistics.

``scripts/03b_abides_pair_cache.py`` fills the pair cache. This script reads it and
answers, per cell (one cache directory, one simulation request):

* Did the market work in every pair? Four checks, fixed before new cells are simulated
  (``dotime_market.data.abides_pair_stats``). A cell passes only if all its pairs do.
* How large is the order against the flow before the window (the dose)?
* What is the true effect per bar: nonzero fraction, mean and variance? A run that
  scores models on these pairs asserts those numbers before any model is called.

It reads the cache only and needs numpy, not torch or the simulator. Each selected cell
gets one JSON report under ``--out``. Cells are selected by the values of their request,
and a selector that is not given matches every cell.

Usage:
    # every cell of the default cache
    python scripts/03c_abides_pair_stats.py
    # the held-out suite of the paper, with the query bars of its uniform draw replayed
    python scripts/03c_abides_pair_stats.py --quantity-per-wake 40 --num-noise-agents 500 \
        --exec-window 09:45:00 10:00:00 --seed0 1000 --n-episodes 1000 --replay-uniform-draw
    # gate a new cell and require the same histories as the cell of another order size
    python scripts/03c_abides_pair_stats.py --quantity-per-wake 80 --num-noise-agents 500 \
        --exec-window 09:45:00 10:00:00 --gate \
        --same-history-as data/raw/abides_pairs/e6e8117141763720
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dotime_market.data import abides_pair_stats as stats


def _matches(key: dict, digest: str, args: argparse.Namespace) -> bool:
    """Decide whether a cell fits the selectors of the command line.

    Args:
        key: The request of the cell.
        digest: Directory name of the cell.
        args: Parsed command line.

    Returns:
        ``True`` if every selector that was given equals the cell's value.

    Raises:
        KeyError: If the key lacks a field that a selector addresses.
    """
    if args.digest and digest not in args.digest:
        return False
    config = key["config"]
    selectors = [
        (args.quantity_per_wake, key["quantity_per_wake"]),
        (args.bar, key["bar"]),
        (args.end_time, config["end_time"]),
        (args.num_noise_agents, config["num_noise_agents"]),
        (args.num_value_agents, config["num_value_agents"]),
        # The key holds the window as a JSON list and argparse returns a list as well.
        (args.exec_window, list(config["exec_window"])),
    ]
    return all(wanted is None or wanted == value for wanted, value in selectors)


def _load_cell_dir(cell_dir: Path) -> tuple[dict, list]:
    """Read every pair of a cell that is named by its directory.

    Args:
        cell_dir: A directory ``<cache root>/<digest>``.

    Returns:
        The key of the cell and its ``(seed, obs, intv)`` pairs.

    Raises:
        SystemExit: If the directory is not a cell of a pair cache.
    """
    for digest, key in stats.iter_cells(cell_dir.parent):
        if digest == cell_dir.name:
            return key, stats.load_cell(cell_dir.parent, key)
    raise SystemExit(f"{cell_dir} is not a cell of an ABIDES pair cache")


def _print_cell(report: dict, bars: list[int]) -> None:
    """Print the one-line summary of a cell and its target statistics at chosen bars.

    Args:
        report: Output of ``abides_pair_stats.cell_report``.
        bars: Bars to print. Bars that the report does not hold are skipped.

    Returns:
        None.
    """
    gate, dose, share = report["gate"], report["dose"], report["order_share_of_volume"]
    failed = {name: len(seeds) for name, seeds in gate["failures"].items() if seeds}
    verdict = "pass" if gate["passed"] else f"FAIL {gate['failed_pairs']}/{gate['n_pairs']} {failed}"
    print(f"{report['digest']}  size {report['quantity_per_wake']:>3}  window "
          f"{report['onset_bar']}-{report['end_bar']}  pairs {report['n_pairs']:>4}  "
          f"dose {dose['mean']:.2f}+-{dose['sd']:.2f} (>3: {100 * dose['share_above_3']:.1f}%)  "
          f"share of volume {share['percentiles']['50']:.2f} (max {share['max']:.2f})  "
          f"bps per 10 shares {report['effect_per_10_shares_first_3_bars']:.3f}  "
          f"largest |effect| {gate['largest_abs_effect_bps']:.1f} bps  gate {verdict}")
    raw, std = report["effect_log_bps"], report["effect_standardized"]
    index = {bar: i for i, bar in enumerate(raw["bars"])}
    for bar in bars:
        if bar not in index:
            continue
        i = index[bar]
        print(f"    bar {bar:>3}: nonzero {100 * raw['nonzero_fraction'][i]:5.1f}%  "
              f"mean {raw['mean'][i]:7.3f} bps  SD {np.sqrt(raw['variance'][i]):6.3f} bps  |  "
              f"standardized mean {std['mean'][i]:7.3f}  SD {np.sqrt(std['variance'][i]):6.3f}")


def main() -> None:
    """Parse the arguments, write one report per selected cell and print the summaries.

    Returns:
        None.

    Raises:
        SystemExit: With a message if no cell matches or a seed is missing, and with
            status 1 if ``--gate`` or ``--same-history-as`` finds a failure.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="data/raw/abides_pairs", metavar="DIR",
                    help="root of the pair cache")
    ap.add_argument("--out", default="output/abides_pair_stats", metavar="DIR",
                    help="directory of the JSON reports, one per cell")
    ap.add_argument("--digest", action="append", default=[], metavar="HEX",
                    help="select a cell by its directory name (repeatable)")
    ap.add_argument("--quantity-per-wake", type=int, default=None)
    ap.add_argument("--bar", default=None)
    ap.add_argument("--end-time", default=None)
    ap.add_argument("--num-noise-agents", type=int, default=None)
    ap.add_argument("--num-value-agents", type=int, default=None)
    ap.add_argument("--exec-window", nargs=2, default=None, metavar=("START", "END"))
    ap.add_argument("--seed0", type=int, default=None,
                    help="first seed to read (default: every cached seed of the cell)")
    ap.add_argument("--n-episodes", type=int, default=None,
                    help="number of consecutive seeds from --seed0")
    ap.add_argument("--bars", type=int, nargs="+", default=None, metavar="BAR",
                    help="bars whose target statistics are printed (the report holds all "
                         "bars from the onset; default: a few around the window)")
    ap.add_argument("--max-abs-effect-bps", type=float, default=stats.MAX_ABS_EFFECT_BPS,
                    help="threshold of the effect check of the gate")
    ap.add_argument("--gate", action="store_true",
                    help="exit with status 1 if a selected cell fails the health gate")
    ap.add_argument("--same-history-as", default=None, metavar="CELL_DIR",
                    help="cell directory whose runs without the order must equal those of "
                         "every selected cell before the window, seed by seed")
    ap.add_argument("--replay-uniform-draw", action="store_true",
                    help="also report the effect at the query bars that build_abides_suite "
                         "draws for the suite starting at --seed0")
    args = ap.parse_args()
    if (args.seed0 is None) != (args.n_episodes is None):
        ap.error("--seed0 and --n-episodes go together")
    if args.n_episodes is not None and args.n_episodes < 1:
        ap.error("--n-episodes must be at least 1")
    if args.replay_uniform_draw and args.seed0 is None:
        ap.error("--replay-uniform-draw needs --seed0 and --n-episodes")
    seeds = None if args.seed0 is None else range(args.seed0, args.seed0 + args.n_episodes)

    cells = [(digest, key) for digest, key in stats.iter_cells(args.cache)
             if _matches(key, digest, args)]
    if not cells:
        raise SystemExit(f"no cell of {args.cache} matches the selectors")
    reference = None
    if args.same_history_as is not None:
        reference = _load_cell_dir(Path(args.same_history_as))[1]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for digest, key in cells:
        try:
            pairs = stats.load_cell(args.cache, key, seeds)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        report = stats.cell_report(pairs, key, max_abs_effect_bps=args.max_abs_effect_bps)
        if args.replay_uniform_draw:
            report["uniform_draw"] = stats.uniform_draw_report(pairs, key, args.seed0)
        if reference is not None:
            report["same_history"] = stats.differing_histories(pairs, reference)
            report["same_history"]["reference"] = Path(args.same_history_as).name

        # A report of a seed range must not replace the report of the whole cell.
        suffix = "" if seeds is None else f"_seeds{seeds[0]}-{seeds[-1]}"
        path = out_dir / f"{digest}{suffix}.json"
        path.write_text(json.dumps(stats.to_jsonable(report), indent=1, allow_nan=False) + "\n",
                        encoding="utf-8")

        onset, end, last = report["onset_bar"], report["end_bar"], report["n_bars"] - 1
        default_bars = sorted({onset + 4, end - 1, end + 1, end + 5, last} & set(range(onset, last + 1)))
        _print_cell(report, default_bars if args.bars is None else args.bars)
        if args.replay_uniform_draw:
            draw = report["uniform_draw"]
            parts = ", ".join(f"{name} n={s['n']}" for name, s in draw["strata"].items())
            print(f"    uniform draw from seed0 {draw['seed0']}: standardized mean "
                  f"{draw['standardized_mean']:.4f} ({parts})")
        if reference is not None:
            same = report["same_history"]
            print(f"    same history as {same['reference']}: {same['common_seeds']} common seeds, "
                  f"pre-window differs for {len(same['pre_window_differs'])}, run without the "
                  f"order differs for {len(same['no_order_run_differs'])}")
            failed |= bool(same["pre_window_differs"]) or same["common_seeds"] == 0
        if args.gate and not report["gate"]["passed"]:
            failed = True
        print(f"    report: {path}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
