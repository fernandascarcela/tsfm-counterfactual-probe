"""Tests of the Tennessee Eastman pairs.

Most tests use a small synthetic system and need neither the simulator nor the download. Two
tests run the simulator and one reads the released pairs. They are skipped when missing.

Run from the root of the repository: ``python -m pytest bundles/tep/tests -q``
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "bundles" / "tep" / "code")]

import tep_pairs as tp

RELEASED = ROOT / "data" / "tep_pairs_v1"
CONTEXT, WINDOW, HISTORIES = 128, 6, 8


@pytest.fixture
def pairs() -> tp.Pairs:
    """Build pairs of a noisy linear system with a known, slow response.

    Returns:
        Eight histories of the separator level loop that pass the gate.
    """
    rng = np.random.default_rng(1)
    doses = np.array(tp.DOSES)
    rows = CONTEXT + WINDOW
    stored = []
    for i in range(HISTORIES):
        level = np.repeat(50 + rng.uniform(-2, 2, rows // 8 + 1), 8)[:rows]
        level[CONTEXT:] = level[CONTEXT - 1]
        noise = rng.normal(0, 0.02, (rows, tp.N_MEASUREMENTS))
        gain = np.linspace(0.5, 1.5, tp.N_MEASUREMENTS)

        def run(setpoint, noise=noise, gain=gain):
            """Return the measurements of a first-order lag behind the set-point."""
            state, out = np.full(tp.N_MEASUREMENTS, 50.0), []
            for value in setpoint:
                state = state + 0.5 * (50 + gain * (value - 50) - state)
                out.append(state)
            return np.array(out) + noise

        dose = (1 - 2 * (i % 2)) * doses
        do_value = level[:CONTEXT].mean() + dose * level[:CONTEXT].std()
        hold = run(level)
        arms = [run(np.r_[level[:CONTEXT], np.full(WINDOW, v)]) for v in do_value]
        stored.append(
            {
                "seeds": np.int64(2 * i + 1),
                "dose": dose,
                "do_value": do_value,
                "context": hold[:CONTEXT],
                "context_setpoint": level[:CONTEXT],
                "hold": hold[CONTEXT:],
                "hold_setpoint": level[CONTEXT:],
                "arms": np.stack([a[CONTEXT:] for a in arms]),
                "arm_setpoint": np.repeat(do_value[:, None], WINDOW, 1),
                "same_start": np.ones(6, bool),
                "alive": np.ones(6, bool),
                "noise_state": np.full(6, 7.0 + i),
                "hold_repeats": np.bool_(True),
            }
        )
    meta = {"loop": "separator_level", "split": "scored", "doses": list(tp.DOSES)}
    return tp.Pairs(
        **{k: np.stack([h[k] for h in stored]) for k in stored[0]}, meta=meta
    )


def test_clean_pairs_pass(pairs):
    """Every pair of the synthetic system is valid."""
    verdict = tp.gate(pairs)
    assert verdict["passed"]
    assert verdict["pairs"] == HISTORIES * len(tp.DOSES)
    assert not any(verdict["failures_per_check"].values())


@pytest.mark.parametrize(
    ("field", "index", "value", "check", "failing"),
    [
        ("arm_setpoint", (2, 3, 5), 51.0, "setpoint_held", 1),
        ("hold_setpoint", (2, 0), 51.0, "setpoint_held", 5),
        ("arms", (0, 1, 2, 3), np.nan, "finite", 1),
        ("context", (4, 9, 1), np.inf, "finite", 5),
        ("alive", (5, 1), False, "no_shutdown", 1),
        ("alive", (5, 0), False, "no_shutdown", 5),
        ("same_start", (1, 2), False, "same_state_at_onset", 1),
        ("noise_state", (3, 4), 1.0, "same_noise", 1),
        ("hold_repeats", (6,), False, "hold_arm_repeats", 5),
    ],
)
def test_gate_catches_every_fault(pairs, field, index, value, check, failing):
    """One wrong entry fails its pair, or all pairs of a history if the hold arm is hit."""
    broken = getattr(pairs, field).copy()
    broken[index] = value
    verdict = tp.gate(replace(pairs, **{field: broken}))
    assert not verdict["passed"]
    assert verdict["failing_pairs"] == failing
    assert {k for k, n in verdict["failures_per_check"].items() if n} == {check}


def test_failing_loop_gives_no_statistics_and_no_episodes(pairs, tmp_path):
    """One stopped arm blocks its whole loop, in the report and in the loader."""
    arms, alive = pairs.arms.copy(), pairs.alive.copy()
    arms[2, 4, -1], alive[2, 5] = np.nan, False
    broken = replace(pairs, arms=arms, alive=alive)
    result = tp.report(broken, (1, 6))
    assert result["gate"]["failing_pairs"] == 1
    assert not {"effects", "context_regression", "by_window_row"} & set(result)
    (stopped,) = result["stopped_arms"]
    assert (stopped["seed"], stopped["dose"]) == (5, 8.0)
    assert stopped["finite_window_rows"] == WINDOW - 1
    tp.write_pairs(tmp_path / "separator_level.npz", broken)
    with pytest.raises(ValueError, match="fails the gate"):
        tp.load_episodes(tmp_path, loops=("separator_level",))


def test_archive_round_trip(pairs, tmp_path):
    """Writing and reading keeps every byte."""
    tp.write_pairs(tmp_path / "separator_level.npz", pairs)
    back = tp.read_pairs(tmp_path, "separator_level")
    assert back.meta == pairs.meta
    for name, value in vars(pairs).items():
        if name != "meta":
            assert np.array_equal(getattr(back, name), value), name
    with pytest.raises(FileNotFoundError):
        tp.read_pairs(tmp_path, "stripper_level")


def test_context_regression_finds_the_linear_response(pairs):
    """The reference beats the zero-effect anchor clearly on a linear system."""
    cols = tp.columns(pairs)
    score = tp.nrmse(tp.context_regression(cols), cols.effect, draws=200)
    assert score["low"] <= score["nrmse"] <= score["high"] < 0.3


def test_step_zero_accepts_the_same_pairs_and_rejects_swapped_arms(pairs):
    """The published statistics identify the data, their scaling and the arm order."""
    reference = json.loads(json.dumps(tp.report(pairs, (1, 6))))
    lines = []
    tp.step_zero(pairs, tp.columns(pairs), reference, (6,), lines.append)
    assert len(lines) == 4 * len(tp.DOSES)
    swapped = replace(pairs, arms=pairs.arms[:, ::-1])
    with pytest.raises(ValueError, match="expected"):
        tp.step_zero(swapped, tp.columns(swapped), reference, (6,), lines.append)


def test_episodes_fit_the_harness(pairs):
    """The probe reads window, query, effect and covariate of every episode correctly."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("dotime")
    from probe.adapters.base import Forecast, Interface, ModelAdapter
    from probe.interfaces import parse_episode, run_episode

    class Echo(ModelAdapter):
        """Dummy model: the forecast is the last known treatment value, or zero."""

        name, interface = "echo", Interface.P1

        def _forecast(self, context, horizon, outcome_index, known_future=None):
            """Return a constant forecast and keep the covariate for inspection."""
            self.seen = known_future
            level = 0.0 if known_future is None else known_future[0][-1]
            return Forecast(point=np.full(horizon, level), quantiles=None)

    outcomes = pairs.loop.outcomes
    episodes = tp.make_episodes(
        pairs, outcomes, window_rows=(1, 4, 6), null_control=True
    )
    assert len(episodes) == HISTORIES * (len(tp.DOSES) + 1) * len(outcomes) * 3
    model = Echo()
    for ep in episodes:
        inp = parse_episode(ep, tp.SUITE_LAYOUT)
        m = ep.metadata
        assert (inp.t_start, inp.t_end) == (CONTEXT, CONTEXT + WINDOW)
        assert inp.query_step == CONTEXT + m["window_row"] - 1
        assert inp.treatment_value == m["dose"]
        assert torch.equal(ep.x_obs[:CONTEXT], ep.x_int[:CONTEXT])
        assert inp.true_effect == pytest.approx(float(m["y_causal_effect"]), abs=1e-5)
        result = run_episode(model, ep, tp.SUITE_LAYOUT)
        assert np.all(model.seen[0] == m["dose"])
        assert len(model.seen[0]) == m["window_row"]
        assert result.pred_p1.point[-1] - result.pred_p0.point[-1] == m["dose"]
        if m["arm"] == "hold":
            assert inp.true_effect == 0
        else:
            assert abs(m["dose"]) in tp.DOSES
            assert np.sign(inp.true_effect) == np.sign(m["step"])


def test_headline_outcomes_follow_the_pilot():
    """The headline list is the pre-stated rule applied to the pilot, nothing else."""
    for loop, outcomes in tp.HEADLINE.items():
        pilot = json.loads((tp.STATS / "pilot" / f"{loop}.json").read_text())
        assert pilot["split"] == "pilot"
        verdicts = {}
        for r in pilot["context_regression"]:
            if r["dose"] == "all":
                verdicts.setdefault(r["outcome"], {})[r["rows"]] = r["high"] < 1
        assert all(set(v) == {"window", "queried"} for v in verdicts.values())
        rule = [outcome for outcome, v in verdicts.items() if all(v.values())]
        assert list(outcomes) == rule


def test_seeds_are_odd_distinct_and_split():
    """No seed is shared, and a longer list extends the shorter one."""
    pytest.importorskip("tep")
    import tep_simulate as ts

    seeds = [ts.history_seeds(x, s, 1000) for x in tp.LOOPS for s in ts.SPLITS]
    assert len(np.unique(np.concatenate(seeds))) == 6000
    assert all((s % 2 == 1).all() and s.max() < 2**31 for s in seeds)
    assert np.array_equal(
        ts.history_seeds("separator_level", "scored", 5), seeds[3][:5]
    )


def test_simulated_twins_equal_runs_from_the_seed():
    """A copied simulator continues exactly like a run that was never copied."""
    pytest.importorskip("tep")
    import tep_simulate as ts

    design = ts.Design(300, 60, 12, 3, first_change=(2, 4), gap=(3, 5))
    for loop in tp.LOOPS:
        seed = int(ts.history_seeds(loop, "pilot", 1)[0])
        one = ts.simulate_history(loop, seed, -1, design)
        meta = {"loop": loop, "split": "pilot", "doses": list(tp.DOSES)}
        pairs = tp.Pairs(**{k: np.stack([v]) for k, v in one.items()}, meta=meta)
        assert tp.gate(pairs)["passed"]
        assert ts.replay_matches(pairs, 0, -1, design)
        assert ts.replay_matches(pairs, 0, 4, design)


@pytest.mark.skipif(not RELEASED.exists(), reason="released pairs not downloaded")
def test_released_pairs_load():
    """The download passes the gate and matches the published statistics."""
    pytest.importorskip("dotime")
    episodes = tp.load_episodes(RELEASED, log=lambda line: None)
    per_history = sum(len(tp.HEADLINE[loop]) for loop in tp.PASSED)
    assert len(episodes) == 250 * len(tp.DOSES) * len(tp.QUERY_ROWS) * per_history
    with pytest.raises(ValueError, match="no secondary outcome"):
        tp.load_episodes(RELEASED, outcomes="secondary", log=lambda line: None)


@pytest.mark.skipif(not RELEASED.exists(), reason="released pairs not downloaded")
def test_released_verdicts_match_the_loader_default():
    """The loader offers exactly the loops whose released pairs pass the gate."""
    folders = {
        loop: RELEASED if loop in tp.PASSED else RELEASED / "failed_gate"
        for loop in tp.LOOPS
    }
    passed = [x for x, f in folders.items() if tp.gate(tp.read_pairs(f, x))["passed"]]
    assert tuple(passed) == tp.PASSED
