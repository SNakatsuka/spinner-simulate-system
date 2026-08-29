from __future__ import annotations

import ast
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import spinner_sim
from spinner_progress import ConsoleProgress, ProgressEvent
from spinner_sim import (
    LifeGameSpinner,
    ModelLevel,
    SimulationConfig,
    build_default_players,
    build_default_wheel,
    run_analysis,
    simulate,
    stopping_distance_turns,
    transition_matrix,
)


def test_turn_normalization() -> None:
    assert LifeGameSpinner.normalize_turn(0.0) == 0.0
    assert LifeGameSpinner.normalize_turn(1.0) == 0.0
    assert LifeGameSpinner.normalize_turn(1.25) == 0.25
    assert LifeGameSpinner.normalize_turn(-0.25) == 0.75


@pytest.mark.parametrize("sector", range(1, 11))
def test_sector_round_trip(sector: int) -> None:
    turn = LifeGameSpinner.sector_to_turn(sector)
    assert LifeGameSpinner.turn_to_sector(turn) == sector


def test_stopping_distance() -> None:
    assert stopping_distance_turns(6.0, 6.0) == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("omega", "friction"),
    [(-1.0, 6.0), (1.0, 0.0), (1.0, -1.0)],
)
def test_stopping_distance_rejects_invalid_inputs(
    omega: float,
    friction: float,
) -> None:
    with pytest.raises(ValueError):
        stopping_distance_turns(omega, friction)


def test_reproducibility() -> None:
    config = SimulationConfig(model=ModelLevel.MODEL_3, n_spins=250, seed=77)
    first = simulate(build_default_wheel(), build_default_players(), config)
    second = simulate(build_default_wheel(), build_default_players(), config)
    pd.testing.assert_frame_equal(first, second)


def test_model0_is_near_uniform_with_fixed_seed() -> None:
    config = SimulationConfig(model=ModelLevel.MODEL_0, n_spins=20_000, seed=9)
    results = simulate(build_default_wheel(), build_default_players(), config)
    probabilities = (
        results["result"].value_counts(normalize=True).reindex(range(1, 11), fill_value=0)
    )
    assert np.max(np.abs(probabilities.to_numpy() - 0.1)) < 0.012


def test_transition_matrix_valid_rows_sum_to_one() -> None:
    config = SimulationConfig(model=ModelLevel.MODEL_2, n_spins=1_000, seed=4)
    results = simulate(build_default_wheel(), build_default_players(), config)
    matrix = transition_matrix(results).to_numpy()
    row_sums = matrix.sum(axis=1)
    assert np.allclose(row_sums[row_sums > 0], 1.0)


def test_progress_callback_reaches_completion() -> None:
    events: list[ProgressEvent] = []
    config = SimulationConfig(model=ModelLevel.MODEL_1, n_spins=25, seed=1)
    simulate(
        build_default_wheel(),
        build_default_players(),
        config,
        progress_callback=events.append,
    )
    assert events[0].completed == 0
    assert events[-1].completed == events[-1].total == 25
    assert events[-1].model == "model1"


def test_console_progress_shows_completion() -> None:
    stream = io.StringIO()
    progress = ConsoleProgress(stream=stream)
    progress(ProgressEvent(phase="spins", completed=0, total=10, model="model0"))
    progress(ProgressEvent(phase="spins", completed=10, total=10, model="model0"))
    output = stream.getvalue()
    assert "100%" in output
    assert "done" in output


def test_console_progress_does_not_emit_ansi_erase_sequences() -> None:
    class TtyBuffer(io.StringIO):
        def isatty(self) -> bool:
            return True

    stream = TtyBuffer()
    progress = ConsoleProgress(stream=stream)
    progress(
        ProgressEvent(
            phase="analysis",
            completed=4,
            total=5,
            model="model0",
            detail="building HTML report",
        )
    )
    progress(
        ProgressEvent(
            phase="analysis",
            completed=5,
            total=5,
            model="model0",
            detail="complete",
        )
    )
    output = stream.getvalue()
    assert "\x1b[2K" not in output
    assert output.endswith("\n")


def test_analysis_generates_self_contained_html_report(tmp_path: Path) -> None:
    config = SimulationConfig(model=ModelLevel.MODEL_3, n_spins=100, seed=2)
    results = simulate(build_default_wheel(), build_default_players(), config)
    analysis = run_analysis(results, tmp_path, n_bootstrap=5)

    report = analysis["report_path"]
    content = report.read_text(encoding="utf-8")
    assert "model3 spinner report" in content
    assert "data:image/png;base64," in content
    assert (tmp_path / "transition_deviation.png").exists()


def test_simulation_core_does_not_use_pi_or_radian_conversion() -> None:
    tree = ast.parse(Path(spinner_sim.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert not (
                node.attr == "pi"
                and isinstance(node.value, ast.Name)
                and node.value.id in {"math", "np", "numpy"}
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"radians", "degrees"}
