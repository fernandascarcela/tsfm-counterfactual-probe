"""Count the shares of the metaorder that were actually filled, for every pair of a cached cell.

A cached pair stores the shares the metaorder submitted, not the shares that were filled.
ABIDES drops the part of a market order that finds no resting order on the other side,
so the two can differ. This script runs the with-order simulation of every seed again,
reads the filled shares from the position of the metaorder agent, and checks that the
traded volume and signed flow of the fresh run equal the cached pair on every bar.

Needs ABIDES. It reads the cache and writes one JSON file. The workers run in private
temporary directories, because every kernel run writes ``./log/<start second>/``.

Usage:
    python audit_fills.py --cache data/raw/abides_pairs --quantity-per-wake 40 \
        --seed0 1000 --n-episodes 1000 --workers 64 --out fills/
    python audit_fills.py --cache data/raw/abides_pairs_dose_test --quantity-per-wake 220 \
        --num-value-agents 200 --seed0 1000 --n-episodes 1000 --workers 64 --out fills/

The market has 500 noise agents, as every cell of the dose programme.
"""

import argparse
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _enter_private_dir(root: str) -> None:
    """Move a worker process into a working directory of its own (see scripts/03b)."""
    own = Path(root) / f"worker_{os.getpid()}"
    own.mkdir()
    os.chdir(own)


def _work(job: tuple) -> dict:
    """Simulate the with-order run of one seed and compare it with the cached pair.

    Args:
        job: ``(seed, quantity, config_kw, cache, key)``.

    Returns:
        Seed, submitted and filled shares, the lower bound on the unfilled shares that the
        cached bars alone give, and whether the fresh bars equal the cached ones.
    """
    from abides_core import abides

    from dotime_market.data import abides_builder as builder
    from dotime_market.data import abides_pair_stats as stats

    seed, quantity, config_kw, cache, key = job
    config = builder.build_market_config(seed, quantity, **config_kw)
    bar_ns = builder.str_to_ns("30s")
    meta = {k: v for k, v in config.items() if k.startswith("_")}
    end_state = abides.run({k: v for k, v in config.items() if not k.startswith("_")})
    book = end_state["agents"][0].order_books[meta["_ticker"]]
    agent = end_state["agents"][-1]
    t0, t1 = meta["_mkt_open"], meta["_mkt_close"]
    n_bars = int((t1 - t0) // bar_ns)
    buy, sell = np.zeros(n_bars), np.zeros(n_bars)
    for t, q in book.buy_transactions:
        if t0 <= t < t1:
            buy[int((t - t0) // bar_ns)] += q
    for t, q in book.sell_transactions:
        if t0 <= t < t1:
            sell[int((t - t0) // bar_ns)] += q
    onset = int((meta["_exec_start"] - t0) // bar_ns)
    end = int(np.ceil((meta["_exec_end"] - t0) / bar_ns))
    intv = stats.load_cell(cache, key, [seed])[0][2]
    # The order wakes every 20 seconds from the onset, so 30-second bars alternate between
    # two wakes and one. Buyer-initiated volume below the shares sent in a bar is a lower
    # bound on what was dropped there, computed from the cached bars alone.
    sent = np.array([2 if (b - onset) % 2 == 0 else 1 for b in range(onset, end)]) * quantity
    cached_buy = (intv["volume"][onset:end] + intv["flow"][onset:end]) / 2
    return {
        "seed": seed,
        "submitted": int(agent.submitted_quantity),
        # The agent only buys, so its position is the number of filled shares.
        "filled": int(agent.holdings.get(meta["_ticker"], 0)),
        "unfilled_lower_bound_from_bars": float(np.maximum(0, sent - cached_buy).sum()),
        "bars_equal_cached": bool(np.array_equal(buy - sell, intv["flow"])
                                  and np.array_equal(buy + sell, intv["volume"])
                                  and int(agent.submitted_quantity) == int(intv["submitted"])),
    }


def main() -> None:
    """Audit one cell and write ``<out>/<digest>.json``."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--quantity-per-wake", type=int, required=True)
    ap.add_argument("--num-value-agents", type=int, default=50)
    ap.add_argument("--exec-window", nargs=2, default=None, metavar=("START", "END"))
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--n-episodes", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from dotime_market.data import abides_builder as builder
    from dotime_market.data import abides_pair_stats as stats

    config_kw = {"num_noise_agents": 500, "num_value_agents": args.num_value_agents}
    if args.exec_window is not None:
        config_kw["exec_window"] = tuple(args.exec_window)
    cache = str(Path(args.cache).resolve())
    digest = builder.pair_cache_path(cache, args.seed0, args.quantity_per_wake,
                                     **config_kw).parent.name
    key = dict(stats.iter_cells(cache))[digest]
    seeds = range(args.seed0, args.seed0 + args.n_episodes)
    jobs = [(seed, args.quantity_per_wake, config_kw, cache, key) for seed in seeds]

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="abides_kernel_logs_") as scratch, \
            ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                                initializer=_enter_private_dir, initargs=(scratch,)) as pool:
        rows = list(pool.map(_work, jobs))

    unfilled = np.array([r["submitted"] - r["filled"] for r in rows])
    share = unfilled / np.array([r["submitted"] for r in rows])
    summary = {
        "digest": digest, "key": key, "seed_min": seeds[0], "seed_max": seeds[-1],
        "n_pairs": len(rows),
        "bars_equal_cached": int(sum(r["bars_equal_cached"] for r in rows)),
        "lower_bound_holds": int(sum(r["unfilled_lower_bound_from_bars"] <= u
                                     for r, u in zip(rows, unfilled))),
        "pairs_with_unfilled_shares": int((unfilled > 0).sum()),
        "pairs_unfilled_above_1_percent": int((share > 0.01).sum()),
        "pairs_unfilled_above_5_percent": int((share > 0.05).sum()),
        "pairs_unfilled_above_10_percent": int((share > 0.10).sum()),
        "pairs_unfilled_above_25_percent": int((share > 0.25).sum()),
        "mean_unfilled_share": float(share.mean()),
        "max_unfilled_share": float(share.max()),
        "pairs": rows,
    }
    path = out_dir / f"{digest}.json"
    path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"{digest} size {args.quantity_per_wake} value agents {args.num_value_agents} window "
          f"{key['config']['exec_window']}: {len(rows)} pairs, bars equal the cache in "
          f"{summary['bars_equal_cached']}, pairs with unfilled shares "
          f"{summary['pairs_with_unfilled_shares']} (>1%: {summary['pairs_unfilled_above_1_percent']}, "
          f">5%: {summary['pairs_unfilled_above_5_percent']}, >10%: "
          f"{summary['pairs_unfilled_above_10_percent']}, >25%: "
          f"{summary['pairs_unfilled_above_25_percent']}), mean unfilled share "
          f"{summary['mean_unfilled_share']:.4f}, max {summary['max_unfilled_share']:.3f}, "
          f"lower bound holds in {summary['lower_bound_holds']}", flush=True)


if __name__ == "__main__":
    main()
