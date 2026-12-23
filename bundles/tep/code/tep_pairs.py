"""Read, check and score paired set-point experiments on the Tennessee Eastman process.

One history is one run of the simulator with a set-point that jumps to random levels. At the
onset the run is copied. One copy keeps the last set-point (the hold arm), the others move it
to a do-value. All copies see the same noise, so the difference between an arm and the hold
arm is the effect of the set-point on that history.

This module needs numpy only. ``make_episodes`` also needs ``torch`` and ``dotime``. It
returns episodes in the layout of dot-Continuous-v1, so ``probe.interfaces.run_episode``
takes them as they are.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

SUITE_LAYOUT = "dot-Continuous-v1"
#: Published reports, next to this folder.
STATS = Path(__file__).resolve().parents[1] / "stats"
DOSES = (0.5, 1.0, 2.0, 4.0, 8.0)
N_MEASUREMENTS = 22

#: Name, unit and position of the measurements that become columns of an episode.
MEASUREMENTS = {
    "reactor_temperature": (8, "deg C"),
    "separator_level": (11, "percent"),
    "stripper_level": (14, "percent"),
    "separator_temperature": (10, "deg C"),
    "separator_cooling_water_temperature": (21, "deg C"),
    "reactor_pressure": (6, "kPa gauge"),
}
DOWNSTREAM = (
    "separator_temperature",
    "separator_cooling_water_temperature",
    "reactor_pressure",
)


@dataclass(frozen=True)
class Loop:
    """One control loop whose set-point is the treatment.

    Args:
        controller: Attribute of the simulator's controller that holds the set-point.
        controlled: The measurement that the loop steers to its set-point.
        swing: Largest distance of a context set-point from its base level.
    """

    controller: str
    controlled: str
    swing: float

    @property
    def outcomes(self) -> tuple[str, ...]:
        """Return the outcome columns: the controlled variable, then the downstream ones.

        Returns:
            Four names of :data:`MEASUREMENTS`.
        """
        return (self.controlled, *DOWNSTREAM)


LOOPS = {
    "reactor_temperature": Loop("ctrl18", "reactor_temperature", 0.5),
    "separator_level": Loop("ctrl7", "separator_level", 2.0),
    "stripper_level": Loop("ctrl8", "stripper_level", 2.0),
}
#: Loops that pass :func:`gate` on the scored seeds. The stripper level fails it, because one
#: downward step of dose 8 ends in a safety shutdown. Its pairs are for diagnosis only.
PASSED = ("reactor_temperature", "separator_level")

#: Queried rows after the onset, counted from 1: 6, 36 and 72 minutes. Chosen on the pilot,
#: because most outcomes respond there.
QUERY_ROWS = (2, 12, 24)
#: Headline outcomes, decided on the pilot before the scored seeds were simulated. The rule:
#: the 95% interval of the context regression's nRMSE lies below 1, both over the whole
#: window and over the queried rows. The other outcomes are secondary.
HEADLINE = {
    "reactor_temperature": ("reactor_temperature", *DOWNSTREAM),
    "separator_level": ("separator_level", *DOWNSTREAM),
    "stripper_level": ("stripper_level",),
}


@dataclass(frozen=True)
class Pairs:
    """All histories of one loop. H histories, D doses, C context rows, W window rows.

    Args:
        seeds: Simulator seed per history, ``(H,)``.
        dose: Signed dose per arm, ``(H, D)``.
        do_value: Set-point of every arm in physical units, ``(H, D)``.
        context: The 22 measurements before the onset, ``(H, C, 22)``.
        context_setpoint: The set-point in force before each context row, ``(H, C)``.
        hold: Measurements of the hold arm, ``(H, W, 22)``.
        hold_setpoint: Set-point of the hold arm as the controller reports it, ``(H, W)``.
        arms: Measurements of the dose arms, ``(H, D, W, 22)``.
        arm_setpoint: Set-point of the dose arms as reported, ``(H, D, W)``.
        same_start: The copy equals the last context row, ``(H, 1 + D)``, hold arm first.
        alive: The arm ran to its end without a shutdown, ``(H, 1 + D)``, hold arm first.
        noise_state: State of the random generator after the window, ``(H, 1 + D)``.
        hold_repeats: A second hold arm equals the first bit for bit, ``(H,)``.
        meta: Loop, split, design and software versions.
    """

    seeds: np.ndarray
    dose: np.ndarray
    do_value: np.ndarray
    context: np.ndarray
    context_setpoint: np.ndarray
    hold: np.ndarray
    hold_setpoint: np.ndarray
    arms: np.ndarray
    arm_setpoint: np.ndarray
    same_start: np.ndarray
    alive: np.ndarray
    noise_state: np.ndarray
    hold_repeats: np.ndarray
    meta: dict

    @property
    def loop(self) -> Loop:
        """Return the loop that these pairs belong to.

        Returns:
            The entry of :data:`LOOPS`.

        Raises:
            KeyError: If the archive names an unknown loop.
        """
        return LOOPS[self.meta["loop"]]


def write_pairs(path: Path, pairs: Pairs) -> None:
    """Write one loop to a compressed archive.

    Args:
        path: The ``.npz`` file.
        pairs: The histories.

    Returns:
        None.

    Raises:
        OSError: If the file cannot be written.
    """
    arrays = {f.name: getattr(pairs, f.name) for f in fields(Pairs) if f.name != "meta"}
    # the metadata is a JSON string, so that reading never needs pickle
    np.savez_compressed(path, **arrays, meta=json.dumps(pairs.meta, sort_keys=True))


def read_pairs(folder: str | Path, loop: str) -> Pairs:
    """Read one loop from the downloaded folder.

    Args:
        folder: Folder with one ``<loop>.npz`` per loop.
        loop: A key of :data:`LOOPS`.

    Returns:
        The histories of that loop.

    Raises:
        KeyError: If the loop is unknown.
        FileNotFoundError: If the archive is missing.
        ValueError: If the archive belongs to another loop.
    """
    if loop not in LOOPS:
        raise KeyError(f"unknown loop {loop!r}, choose from {sorted(LOOPS)}")
    with np.load(Path(folder) / f"{loop}.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        pairs = Pairs(
            **{f.name: z[f.name] for f in fields(Pairs) if f.name != "meta"}, meta=meta
        )
    if meta["loop"] != loop:
        raise ValueError(f"{loop}.npz holds the loop {meta['loop']!r}")
    return pairs


def gate(pairs: Pairs) -> dict:
    """Check that every pair is a valid twin.

    The rules were fixed before the scored seeds were simulated. A loop passes only if
    every pair passes. Failing pairs are counted and never removed, because dropping pairs
    by their outcome would bias the truth of the rest.

    Args:
        pairs: The histories of one loop.

    Returns:
        Number of pairs, failing pairs, failures per check and the verdict ``passed``.

    Raises:
        ValueError: If the archive holds no pair.
    """
    shape = pairs.do_value.shape
    if 0 in shape:
        raise ValueError("no pairs to check")
    last = pairs.context_setpoint[:, -1:]
    # each check is a property of a pair, so a broken hold arm fails all pairs of its history
    hold_kept = (pairs.hold_setpoint == last).all(1)[:, None]
    arm_kept = (pairs.arm_setpoint == pairs.do_value[..., None]).all(2)
    context_finite = np.isfinite(pairs.context).all((1, 2))
    hold_finite = np.isfinite(pairs.hold).all((1, 2))
    checks = {
        "same_state_at_onset": pairs.same_start[:, :1] & pairs.same_start[:, 1:],
        "setpoint_held": hold_kept & arm_kept,
        "finite": (context_finite & hold_finite)[:, None]
        & np.isfinite(pairs.arms).all((2, 3)),
        "no_shutdown": pairs.alive[:, :1] & pairs.alive[:, 1:],
        # equal generator states mean that both arms consumed the same draws, row by row
        "same_noise": pairs.noise_state[:, :1] == pairs.noise_state[:, 1:],
        "hold_arm_repeats": np.broadcast_to(pairs.hold_repeats[:, None], shape),
    }
    good = np.logical_and.reduce(list(checks.values()))
    return {
        "pairs": int(good.size),
        "failing_pairs": int((~good).sum()),
        "failures_per_check": {k: int((~v).sum()) for k, v in checks.items()},
        "failing_seeds": [int(s) for s in pairs.seeds[~good.all(1)]],
        "passed": bool(good.all()),
    }


@dataclass(frozen=True)
class Columns:
    """The five episode columns in context units: the set-point, then four outcomes.

    Args:
        names: Column names, the set-point first.
        loc: Context mean per history and column, ``(H, 5)``.
        scale: Context standard deviation (``ddof=0``), ``(H, 5)``.
        context: Standardised context, ``(H, C, 5)``.
        hold: Standardised hold arm, ``(H, W, 5)``.
        arms: Standardised dose arms, ``(H, D, W, 5)``.
    """

    names: tuple[str, ...]
    loc: np.ndarray
    scale: np.ndarray
    context: np.ndarray
    hold: np.ndarray
    arms: np.ndarray

    @property
    def effect(self) -> np.ndarray:
        """Return the true effect of every arm on the four outcomes.

        Returns:
            Dose arm minus hold arm in context standard deviations, ``(H, D, W, 4)``.
        """
        return (self.arms - self.hold[:, None])[..., 1:]


def columns(pairs: Pairs) -> Columns:
    """Select the five episode columns and standardise them by their own context.

    Only the context sets the units. The window never enters them, so no information about
    the future reaches a model through the scaling.

    Args:
        pairs: The histories of one loop.

    Returns:
        The standardised columns.

    Raises:
        ValueError: If a column is constant in the context of a history.
    """
    index = [MEASUREMENTS[name][0] for name in pairs.loop.outcomes]

    def stack(setpoint: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Put the set-point in front of the outcomes.

        Args:
            setpoint: Set-point per row.
            rows: The 22 measurements per row.

        Returns:
            The five columns per row.
        """
        return np.concatenate([setpoint[..., None], rows[..., index]], axis=-1)

    context = stack(pairs.context_setpoint, pairs.context)
    loc, scale = context.mean(1), context.std(1)
    if not (scale > 0).all():
        raise ValueError("a column is constant in the context")
    hold = (stack(pairs.hold_setpoint, pairs.hold) - loc[:, None]) / scale[:, None]
    arms = stack(pairs.arm_setpoint, pairs.arms) - loc[:, None, None]
    arms /= scale[:, None, None]
    # The do-value is mean + dose * deviation, so the standardised set-point is the dose up
    # to rounding. The exact dose is written instead, because the probe finds the end of the
    # window by comparing this column with the do-value.
    arms[..., 0] = pairs.dose[..., None]
    return Columns(
        names=("setpoint", *pairs.loop.outcomes),
        loc=loc,
        scale=scale,
        context=(context - loc[:, None]) / scale[:, None],
        hold=hold,
        arms=arms,
    )


def step_response(setpoint: np.ndarray, outcome: np.ndarray, lags: int) -> np.ndarray:
    """Estimate from the context alone how an outcome follows a set-point step.

    A finite impulse response with a ridge penalty and a smoothness penalty. Both weights
    were fixed in a pilot and are not tuned per loop, outcome or history.

    Args:
        setpoint: Standardised set-point of the context, ``(C,)``.
        outcome: Standardised outcome of the context, ``(C,)``.
        lags: Number of response rows, including the row of the step itself.

    Returns:
        Response to a unit step after 1 to ``lags`` rows, ``(lags,)``.

    Raises:
        ValueError: If the context is shorter than the response.
    """
    n = len(outcome)
    if n <= 2 * lags:
        raise ValueError(f"{n} context rows are too few for {lags} lags")
    # one more lag than reported, so that the last reported row is not at the edge
    order = lags + 1
    padded = np.concatenate([np.full(order - 1, setpoint[0]), setpoint])
    lagged = np.lib.stride_tricks.sliding_window_view(padded, order)[:, ::-1]
    x, y = lagged[lags:], outcome[lags:]
    x, y = x - x.mean(0), y - y.mean()
    rough = np.diff(np.eye(order), axis=0)
    penalty = 0.9 * np.eye(order) + 15.0 * rough.T @ rough
    return np.cumsum(np.linalg.solve(x.T @ x + penalty, x.T @ y))[:lags]


def context_regression(cols: Columns) -> np.ndarray:
    """Predict every effect with :func:`step_response`, a reference without any training.

    Args:
        cols: Standardised columns of one loop.

    Returns:
        Predicted effects with the shape of ``cols.effect``.

    Raises:
        ValueError: If the context is too short.
    """
    h, _, w, k = cols.effect.shape
    response = np.empty((h, w, k))
    for i in range(h):
        for j in range(k):
            response[i, :, j] = step_response(
                cols.context[i, :, 0], cols.context[i, :, j + 1], w
            )
    # the two arms differ by the step from the held level, not by the dose itself
    step = cols.arms[:, :, 0, 0] - cols.hold[:, :1, 0]
    return step[:, :, None, None] * response[:, None]


def nrmse(
    predicted: np.ndarray, truth: np.ndarray, draws: int = 10_000, seed: int = 0
) -> dict:
    """Return the error over the error of predicting no effect, with a bootstrap interval.

    Args:
        predicted: Predicted effects, histories first.
        truth: True effects of the same shape.
        draws: Bootstrap draws.
        seed: Seed of the bootstrap.

    Returns:
        ``nrmse`` and the bounds ``low`` and ``high`` of its 95% interval.

    Raises:
        ValueError: If the shapes differ.
    """
    if predicted.shape != truth.shape:
        raise ValueError("predictions and truth must align")
    axes = tuple(range(1, truth.ndim))
    error, anchor = ((predicted - truth) ** 2).sum(axes), (truth**2).sum(axes)
    # doses and rows of one history share their noise, so whole histories are resampled
    pick = np.random.default_rng(seed).integers(len(truth), size=(draws, len(truth)))
    ratio = np.sqrt(error[pick].sum(1) / anchor[pick].sum(1))
    low, high = np.percentile(ratio, [2.5, 97.5])
    return {
        "nrmse": float(np.sqrt(error.sum() / anchor.sum())),
        "low": float(low),
        "high": float(high),
    }


def effect_table(pairs: Pairs, cols: Columns, window_rows: tuple[int, ...]) -> list:
    """Describe the true effect per outcome, dose and window row.

    Args:
        pairs: The histories of one loop.
        cols: Their standardised columns.
        window_rows: Rows after the onset, counted from 1.

    Returns:
        One entry per cell: nonzero fraction, mean, variance and two gains. A gain is the
        least-squares slope of the effect on the step, both in context deviations. It is
        given for do-values above and below the context mean. Equal gains across doses mean
        a linear response.

    Raises:
        IndexError: If a window row lies outside the window.
    """
    step = cols.arms[:, :, 0, 0] - cols.hold[:, :1, 0]
    above = pairs.dose[:, 0] > 0
    table = []
    for j, outcome in enumerate(cols.names[1:]):
        for d, dose in enumerate(pairs.meta["doses"]):
            for row in window_rows:
                e, x = cols.effect[:, d, row - 1, j], step[:, d]
                table.append(
                    {
                        "outcome": outcome,
                        "dose": dose,
                        "window_row": row,
                        "nonzero_fraction": float((e != 0).mean()),
                        "mean": float(e.mean()),
                        "variance": float(e.var()),
                        # the plant can respond differently in the two directions, so never pool
                        "gain_above": float(
                            e[above] @ x[above] / (x[above] @ x[above])
                        ),
                        "gain_below": float(
                            e[~above] @ x[~above] / (x[~above] @ x[~above])
                        ),
                    }
                )
    return table


def step_zero(
    pairs: Pairs,
    cols: Columns,
    reference: dict,
    window_rows: tuple[int, ...],
    log: Callable[[str], None],
) -> None:
    """Log the target distribution per dose and compare it with the published one.

    Run this before any model. A wrong file, a changed scaling or a swapped arm moves these
    numbers, while a set of random seeds would hide such a fault.

    Args:
        pairs: The histories of one loop.
        cols: Their standardised columns.
        reference: Report of the same loop, as written by :func:`report`.
        window_rows: Rows to log, counted from 1.
        log: Receives one line per outcome, dose and row.

    Returns:
        None.

    Raises:
        ValueError: If the histories or a statistic differ from the reference.
    """
    name, split = pairs.meta["loop"], pairs.meta["split"]
    if (split, len(pairs.seeds)) != (reference["split"], reference["histories"]):
        raise ValueError(f"{name}: the reference describes other histories")
    known = tuple(sorted({e["window_row"] for e in reference["effects"]}))
    for mine, theirs in zip(
        effect_table(pairs, cols, known), reference["effects"], strict=True
    ):
        for key, value in theirs.items():
            same = (
                mine[key] == value
                if isinstance(value, str)
                else np.isclose(mine[key], value, rtol=1e-6, atol=1e-9)
            )
            if not same:
                raise ValueError(f"{name}: {key} is {mine[key]}, expected {theirs}")
    for e in effect_table(pairs, cols, window_rows):
        log(
            f"{name} | {e['outcome']} | dose {e['dose']:g} | window row {e['window_row']} | "
            f"nonzero {e['nonzero_fraction']:.3f} | mean {e['mean']:+.4f} | "
            f"variance {e['variance']:.4f}"
        )


def make_episodes(
    pairs: Pairs,
    outcomes: tuple[str, ...],
    doses: tuple[float, ...] = DOSES,
    window_rows: tuple[int, ...] = QUERY_ROWS,
    null_control: bool = False,
) -> list:
    """Turn pairs into ``dotime`` episodes in the layout of dot-Continuous-v1.

    ``x_obs`` is the context with the hold arm and ``x_int`` the context with a dose arm.
    Column 0 is the set-point. Columns 1 to 4 are the controlled variable, the separator
    temperature, the separator cooling-water temperature and the reactor pressure.

    Args:
        pairs: The histories of one loop.
        outcomes: Queried outcomes, a subset of ``pairs.loop.outcomes``.
        doses: Dose sizes, a subset of the simulated ones.
        window_rows: Queried rows after the onset, counted from 1.
        null_control: Add one episode per history whose do-value is the held set-point. Its
            true effect is exactly zero, so any implied effect comes from the covariate
            being present and not from its value.

    Returns:
        One episode per history, arm, outcome and queried row.

    Raises:
        ValueError: If an outcome, dose or row is not available.
    """
    import torch
    from dotime.benchmarks import Episode
    from dotime.interventions import InterventionSpec, InterventionType

    cols = columns(pairs)
    window, onset = pairs.hold.shape[1], pairs.context.shape[1]
    if not set(outcomes) <= set(pairs.loop.outcomes):
        raise ValueError(f"outcomes must come from {pairs.loop.outcomes}")
    if not set(doses) <= set(pairs.meta["doses"]):
        raise ValueError(f"doses must come from {pairs.meta['doses']}")
    if not all(1 <= row <= window for row in window_rows):
        raise ValueError(f"window rows must lie in 1 to {window}")
    length = onset + window
    episodes = []
    for i, seed in enumerate(pairs.seeds):
        past = cols.context[i]
        x_obs = torch.tensor(np.concatenate([past, cols.hold[i]]), dtype=torch.float32)
        held = float(x_obs[onset, 0])
        arms = []
        for size in doses:
            d = pairs.meta["doses"].index(size)
            x_int = torch.tensor(
                np.concatenate([past, cols.arms[i, d]]), dtype=torch.float32
            )
            arms.append(("dose", float(pairs.dose[i, d]), x_int))
        if null_control:
            arms.append(("hold", held, x_obs))
        for arm, value, x_int in arms:
            intervention = InterventionSpec(
                targets=[0],
                times=list(range(onset, length)),
                intervention_type=InterventionType.HARD,
                values=value,
            )
            for outcome in outcomes:
                j = cols.names.index(outcome)
                for window_row in window_rows:
                    q = onset + window_row - 1
                    y_true = x_int[q, j].reshape(1).clone()
                    metadata = {
                        "outcome": outcome,
                        "kind": "tracking" if j == 1 else "downstream",
                        "headline": outcome in HEADLINE[pairs.meta["loop"]],
                        "arm": arm,
                        "dose": value,
                        "step": value - held,
                        "window_row": window_row,
                        "loc": float(cols.loc[i, j]),
                        "scale": float(cols.scale[i, j]),
                        "unit": MEASUREMENTS[outcome][1],
                        "y_oracle": y_true,
                        "y_causal_effect": y_true - x_obs[q, j],
                    }
                    episodes.append(
                        Episode(
                            x_obs=x_obs,
                            x_int=x_int,
                            intervention=intervention,
                            y_true=y_true,
                            query_target=torch.tensor([j]),
                            query_time=torch.tensor([q / (length - 1)]),
                            structure=pairs.meta["loop"],
                            scm_id=int(seed),
                            metadata=metadata,
                        )
                    )
    return episodes


def load_episodes(
    folder: str | Path,
    loops: tuple[str, ...] = PASSED,
    outcomes: str = "headline",
    doses: tuple[float, ...] = DOSES,
    window_rows: tuple[int, ...] = QUERY_ROWS,
    null_control: bool = False,
    stats: str | Path = STATS,
    log: Callable[[str], None] = print,
) -> list:
    """Read the pairs, check them, and return episodes for ``run_episode``.

    Args:
        folder: Folder with one ``<loop>.npz`` per loop.
        loops: Loops to load. The default is every loop that passes the gate.
        outcomes: ``"headline"``, ``"secondary"`` or ``"all"``.
        doses: Dose sizes to load.
        window_rows: Queried rows after the onset, counted from 1.
        null_control: Add the episodes with the held set-point as do-value.
        stats: Folder with the published report of every loop.
        log: Receives the lines of the step-zero check.

    Returns:
        The episodes of all loops.

    Raises:
        ValueError: If a loop fails the gate, a statistic differs from the published one,
            ``outcomes`` is unknown, or the selection holds no episode.
    """
    if outcomes not in ("headline", "secondary", "all"):
        raise ValueError("outcomes must be 'headline', 'secondary' or 'all'")
    episodes = []
    for name in loops:
        pairs = read_pairs(folder, name)
        verdict = gate(pairs)
        if not verdict["passed"]:
            raise ValueError(f"{name} fails the gate: {verdict}")
        reference = json.loads((Path(stats) / f"{name}.json").read_text())
        step_zero(pairs, columns(pairs), reference, window_rows, log)
        headline = HEADLINE[name]
        chosen = {
            "all": pairs.loop.outcomes,
            "headline": headline,
            "secondary": tuple(o for o in pairs.loop.outcomes if o not in headline),
        }[outcomes]
        episodes += make_episodes(pairs, chosen, doses, window_rows, null_control)
    if not episodes:
        # both passing loops have headline outcomes only, so "secondary" would score nothing
        raise ValueError(f"no {outcomes} outcome in {loops}")
    return episodes


def report(pairs: Pairs, queried: tuple[int, ...] = QUERY_ROWS) -> dict:
    """Collect gate, effect statistics and the reference regression of one loop.

    Args:
        pairs: The histories of one loop.
        queried: Queried rows after the onset, counted from 1.

    Returns:
        A dict that can be written as JSON. For a loop that fails the gate it lists the
        failing pairs and holds no effect statistics.

    Raises:
        ValueError: If the gate cannot be evaluated.
    """
    verdict = gate(pairs)
    summary = {
        "loop": pairs.meta["loop"],
        "split": pairs.meta["split"],
        "histories": len(pairs.seeds),
        "meta": pairs.meta,
        "gate": verdict,
        "do_values_above_mean": int((pairs.dose[:, 0] > 0).sum()),
    }
    if not verdict["passed"]:
        # statistics over the surviving pairs would be selected on the outcome
        finite_rows = np.isfinite(pairs.arms).all(3).sum(2)
        broken = ~pairs.alive[:, 1:] | (finite_rows < pairs.arms.shape[2])
        return summary | {
            "stopped_arms": [
                {
                    "seed": int(pairs.seeds[i]),
                    "dose": float(pairs.dose[i, d]),
                    "do_value": float(pairs.do_value[i, d]),
                    "finite_window_rows": int(finite_rows[i, d]),
                }
                for i, d in np.argwhere(broken)
            ]
        }
    cols = columns(pairs)
    truth, predicted = cols.effect, context_regression(cols)
    doses, window = pairs.meta["doses"], truth.shape[2]
    regression, by_row = [], {}
    for j, outcome in enumerate(cols.names[1:]):
        for rows, index in (
            ("window", list(range(window))),
            ("queried", [r - 1 for r in queried]),
        ):
            t, p = truth[:, :, index, j], predicted[:, :, index, j]
            cell = {"outcome": outcome, "rows": rows}
            regression.append({**cell, "dose": "all", **nrmse(p, t)})
            for d, dose in enumerate(doses):
                regression.append({**cell, "dose": dose, **nrmse(p[:, d], t[:, d])})
        anchor = np.sqrt((truth[..., j] ** 2).mean((0, 1)))
        error = np.sqrt(((predicted - truth)[..., j] ** 2).mean((0, 1)))
        by_row[outcome] = {
            "rms_effect": anchor.tolist(),
            "regression_nrmse": (error / anchor).tolist(),
        }
    return summary | {
        "setpoint_deviation": {
            "mean": float(cols.scale[:, 0].mean()),
            "std": float(cols.scale[:, 0].std()),
        },
        "effects": effect_table(pairs, cols, queried),
        "context_regression": regression,
        "by_window_row": by_row,
    }


def main() -> None:
    """Write the report of every loop in a folder and print the verdicts.

    Returns:
        None.

    Raises:
        SystemExit: If a loop fails the gate.
    """
    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument(
        "--pairs", type=Path, required=True, help="folder with the .npz files"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="folder for the reports"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for loop in LOOPS:
        if not (args.pairs / f"{loop}.npz").exists():
            continue
        result = report(read_pairs(args.pairs, loop))
        (args.out / f"{loop}.json").write_text(json.dumps(result, indent=1) + "\n")
        verdict = result["gate"]
        print(
            f"{loop}: {verdict['pairs']} pairs, {verdict['failing_pairs']} failing, "
            f"gate {'passed' if verdict['passed'] else 'FAILED'}"
        )
        for r in result.get("context_regression", ()):
            if r["dose"] == "all" and r["rows"] == "queried":
                print(
                    f"  {r['outcome']:37s} regression nRMSE {r['nrmse']:.2f} "
                    f"[{r['low']:.2f}, {r['high']:.2f}]"
                )
        if not verdict["passed"]:
            failed.append(loop)
    if failed:
        raise SystemExit(f"gate failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
