"""Simulate paired set-point experiments on the Tennessee Eastman process.

Every history starts one closed-loop run. After a burn-in the set-point of one control loop
jumps to random levels. At the onset the simulator is copied, including the state of its
random generator. One copy keeps the last set-point, five others move it to do-values of
growing dose. The copies see the same noise, so their difference is the effect of the step.

Needs numpy and the ``tep`` package, see the README of this folder. Example:

    python tep_simulate.py --loop separator_level --split scored --histories 250 \\
        --workers 12 --out pairs
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
from tep_pairs import DOSES, LOOPS, N_MEASUREMENTS, Pairs, gate, write_pairs

MASTER_SEED = 20261223
SPLITS = ("pilot", "scored")
MAX_HISTORIES = 1000
#: Commit of github.com/jkitchin/tennessee-eastman-profbraatz that wrote the released pairs.
SIMULATOR_COMMIT = "9a6c8e5fcef4a2850778704e7793c87b0a187005"


@dataclass(frozen=True)
class Design:
    """Timing of one history. The defaults are the released design.

    Args:
        burn_in_s: Seconds before the first recorded row.
        row_s: Seconds per row.
        context: Rows before the onset.
        window: Rows after the onset. The do-value holds on all of them.
        first_change: Range of the first context row with a new set-point, end excluded.
        gap: Range of the rows between two set-point changes, end excluded.
    """

    burn_in_s: int = 3600
    row_s: int = 180
    context: int = 256
    window: int = 24
    first_change: tuple[int, int] = (4, 12)
    gap: tuple[int, int] = (6, 19)


def history_seeds(loop: str, split: str, histories: int) -> np.ndarray:
    """Draw the simulator seeds of a loop.

    Seeds are odd, because the simulator multiplies its state modulo 2**32 and every factor
    of two in the seed halves the period. They are drawn at random, because neighbouring
    seeds of such a generator give noise with a fixed offset between histories.

    Args:
        loop: A key of ``LOOPS``.
        split: ``"pilot"`` or ``"scored"``. The two never share a seed.
        histories: Number of seeds. A longer list starts with the shorter one.

    Returns:
        Distinct odd seeds below 2**31.

    Raises:
        ValueError: If the loop or split is unknown or too many seeds are asked for.
    """
    if not 0 < histories <= MAX_HISTORIES:
        raise ValueError(f"histories must lie in 1 to {MAX_HISTORIES}")
    size = (len(LOOPS), len(SPLITS), MAX_HISTORIES)
    draws = np.random.default_rng(MASTER_SEED).integers(2**20, 2**30, size=size)
    if len(np.unique(draws)) != draws.size:
        raise ValueError("the master seed gives a repeated simulator seed")
    return 2 * draws[list(LOOPS).index(loop), SPLITS.index(split), :histories] + 1


def run_context(loop: str, seed: int, design: Design) -> tuple:
    """Run a simulator from its seed to the onset, with random set-point jumps.

    Args:
        loop: A key of ``LOOPS``.
        seed: Seed of the simulator and of the set-point schedule.
        design: Timing of the history.

    Returns:
        The simulator at the onset, the measurements ``(C, 22)``, the set-points ``(C,)``
        and whether the plant is still running. Rows after a shutdown stay NaN.

    Raises:
        ImportError: If the ``tep`` package is missing.
    """
    from tep import TEPSimulator
    from tep.simulator import ControlMode

    # The Python backend is required: the Fortran one keeps its state in common blocks,
    # which a copy of the Python object would share.
    sim = TEPSimulator(
        random_seed=int(seed), control_mode=ControlMode.CLOSED_LOOP, backend="python"
    )
    sim.initialize()
    knob = getattr(sim.controller, LOOPS[loop].controller)
    base, swing = float(knob.setpoint), LOOPS[loop].swing
    schedule = np.random.default_rng(int(seed))
    rows = np.full((design.context, N_MEASUREMENTS), np.nan)
    setpoint = np.full(design.context, np.nan)
    alive = sim.step(design.burn_in_s)
    change = int(schedule.integers(*design.first_change))
    for row in range(design.context):
        if row == change:
            knob.setpoint = base + float(schedule.uniform(-swing, swing))
            change += int(schedule.integers(*design.gap))
        alive = alive and sim.step(design.row_s)
        if not alive:
            break
        rows[row] = sim.get_measurements()[:N_MEASUREMENTS]
        setpoint[row] = knob.setpoint
    return sim, rows, setpoint, alive


def run_window(sim, loop: str, do_value: float | None, design: Design) -> tuple:
    """Continue a simulator through the window. The object passed in is advanced.

    Args:
        sim: A simulator at the onset.
        loop: A key of ``LOOPS``.
        do_value: New set-point, or None to keep the last one.
        design: Timing of the history.

    Returns:
        The measurements ``(W, 22)``, the set-point that the controller reports after every
        row ``(W,)``, whether the plant kept running, and the generator state at the end.

    Raises:
        AttributeError: If the simulator lacks the controller of this loop.
    """
    knob = getattr(sim.controller, LOOPS[loop].controller)
    if do_value is not None:
        knob.setpoint = float(do_value)
    rows = np.full((design.window, N_MEASUREMENTS), np.nan)
    setpoint = np.full(design.window, np.nan)
    alive = True
    for row in range(design.window):
        alive = sim.step(design.row_s)
        if not alive:
            break
        rows[row] = sim.get_measurements()[:N_MEASUREMENTS]
        # read back instead of assumed, because an outer controller could overwrite it
        setpoint[row] = knob.setpoint
    return rows, setpoint, alive, float(sim.process._g)


def simulate_history(loop: str, seed: int, sign: int, design: Design) -> dict:
    """Simulate one history with its hold arm and all dose arms.

    Args:
        loop: A key of ``LOOPS``.
        seed: Seed of the history.
        sign: +1 for steps above the context mean, -1 for steps below it.
        design: Timing of the history.

    Returns:
        One entry per array field of ``Pairs``, without the history axis.

    Raises:
        ImportError: If the ``tep`` package is missing.
    """
    sim, context, setpoint, alive = run_context(loop, seed, design)
    dose = sign * np.array(DOSES)
    do_value = setpoint.mean() + dose * setpoint.std()
    arms = []
    for value in (None, *do_value, None):
        twin = copy.deepcopy(sim)
        same = np.array_equal(twin.get_measurements()[:N_MEASUREMENTS], context[-1])
        rows, held, ran, noise = run_window(twin, loop, value, design)
        arms.append((rows, held, alive and ran, noise, same))
    rows, held, ran, noise, same = (np.array(x) for x in zip(*arms))
    return {
        "seeds": np.int64(seed),
        "dose": dose,
        "do_value": do_value,
        "context": context,
        "context_setpoint": setpoint,
        "hold": rows[0],
        "hold_setpoint": held[0],
        "arms": rows[1:-1],
        "arm_setpoint": held[1:-1],
        "same_start": same[:-1],
        "alive": ran[:-1],
        "noise_state": noise[:-1],
        # the last arm repeats the first one and proves that a copy is a faithful twin
        "hold_repeats": np.array_equal(rows[0], rows[-1]),
    }


def replay_matches(pairs: Pairs, history: int, arm: int, design: Design) -> bool:
    """Run one arm from its seed without any copy and compare it with the stored one.

    The released arms continue a copied simulator. This check needs no copy, so it does not
    share a possible fault of the copying step.

    Args:
        pairs: The histories of one loop.
        history: Index of the history.
        arm: Index of the dose arm, or -1 for the hold arm.
        design: Timing of the history.

    Returns:
        True if context and window are equal bit for bit.

    Raises:
        ImportError: If the ``tep`` package is missing.
    """
    loop = pairs.meta["loop"]
    sim, context, _, _ = run_context(loop, int(pairs.seeds[history]), design)
    value = None if arm < 0 else pairs.do_value[history, arm]
    rows, *_ = run_window(sim, loop, value, design)
    stored = pairs.hold[history] if arm < 0 else pairs.arms[history, arm]
    return np.array_equal(context, pairs.context[history]) and np.array_equal(
        rows, stored
    )


def simulator_info() -> dict:
    """Identify the simulator by version and by the content of its source files.

    Returns:
        Package version, the commit of the released pairs and a SHA-256 over the four
        modules that produce the numbers.

    Raises:
        ImportError: If the ``tep`` package is missing.
    """
    import tep

    digest = hashlib.sha256()
    for name in ("constants", "controllers", "python_backend", "simulator"):
        digest.update((Path(tep.__file__).parent / f"{name}.py").read_bytes())
    return {
        "package": "tep",
        "version": metadata.version("tep"),
        "released_with_commit": SIMULATOR_COMMIT,
        "source_sha256": digest.hexdigest(),
    }


def _job(loop: str, seed: int, sign: int, design: Design, path: Path) -> float:
    """Simulate one history into its own file. Runs in a worker process.

    Args:
        loop: A key of ``LOOPS``.
        seed: Seed of the history.
        sign: Direction of the steps.
        design: Timing of the history.
        path: Target file.

    Returns:
        Seconds spent.

    Raises:
        OSError: If the file cannot be written.
    """
    start = time.time()
    part = path.with_suffix(".part.npz")
    np.savez(part, **simulate_history(loop, seed, sign, design))
    # renamed at the end, so that an interrupted run never leaves half a history behind
    part.replace(path)
    return time.time() - start


def simulate_loop(
    loop: str, split: str, histories: int, workers: int, out: Path, design: Design
) -> Pairs:
    """Simulate all histories of a loop in parallel and merge them into one archive.

    Args:
        loop: A key of ``LOOPS``.
        split: ``"pilot"`` or ``"scored"``.
        histories: Number of histories.
        workers: Number of processes.
        out: Folder of the archive. Finished histories stay in a subfolder, so a stopped
            run continues where it ended.
        design: Timing of the histories.

    Returns:
        The merged pairs, also written to ``<out>/<loop>.npz``.

    Raises:
        ValueError: If the loop or split is unknown.
    """
    seeds = history_seeds(loop, split, histories)
    parts = out / "parts" / f"{loop}-{split}"
    parts.mkdir(parents=True, exist_ok=True)
    # signs alternate over random seeds, which balances them exactly
    jobs = [(int(s), 1 - 2 * (i % 2), parts / f"{s}.npz") for i, s in enumerate(seeds)]
    todo = [job for job in jobs if not job[2].exists()]
    print(f"{loop} {split}: {len(jobs)} histories, {len(todo)} to simulate", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        runs = [pool.submit(_job, loop, s, sign, design, p) for s, sign, p in todo]
        for n, run in enumerate(as_completed(runs), 1):
            seconds = run.result()
            if n % 10 == 0 or n == len(runs):
                print(
                    f"  {n} of {len(runs)} done, the last in {seconds:.0f} s",
                    flush=True,
                )
    loaded = [dict(np.load(path)) for *_, path in jobs]
    meta = {
        "loop": loop,
        "split": split,
        "doses": list(DOSES),
        "design": asdict(design),
        "master_seed": MASTER_SEED,
        "simulator": simulator_info(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": f"{platform.system()} {platform.machine()}",
    }
    pairs = Pairs(**{k: np.stack([h[k] for h in loaded]) for k in loaded[0]}, meta=meta)
    write_pairs(out / f"{loop}.npz", pairs)
    return pairs


def main() -> None:
    """Simulate one loop, check the gate and replay some arms from their seeds.

    Returns:
        None.

    Raises:
        SystemExit: If a pair fails the gate or a replay differs.
    """
    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument("--loop", choices=sorted(LOOPS), required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--histories", type=int, default=250)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--replays", type=int, default=4, help="arms to replay from the seed"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    design = Design()
    pairs = simulate_loop(
        args.loop, args.split, args.histories, args.workers, args.out, design
    )
    verdict = gate(pairs)
    print(json.dumps(verdict))
    # spread over histories and arms, the hold arm included
    picks = [
        (int(i), k % (len(DOSES) + 1) - 1)
        for k, i in enumerate(
            np.linspace(0, args.histories - 1, args.replays, dtype=int)
        )
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = [pool.submit(replay_matches, pairs, i, a, design) for i, a in picks]
        equal = sum(run.result() for run in runs)
    print(f"{equal} of {len(picks)} arms equal a run from the seed without any copy")
    if not verdict["passed"] or equal != len(picks):
        raise SystemExit("the pairs are not valid")


if __name__ == "__main__":
    main()
