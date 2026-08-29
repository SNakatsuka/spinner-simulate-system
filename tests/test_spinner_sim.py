from __future__ import annotations

import ast
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import spinner_sim
from spinner_phase import fractional_turns, phase_harmonics, phase_histogram
from spinner_progress import ConsoleProgress, ProgressEvent
from spinner_sim import (
    LifeGameSpinner,
    ModelLevel,
    PlayerOrder,
    SimulationConfig,
    StateMode,
    build_control_seed_schedule,
    build_phase_diagnostic_seed_schedule,
    build_sweep_seed_schedule,
    build_default_players,
    build_default_wheel,
    corrected_mutual_information_lag1,
    mutual_information_bias_bits,
    parse_sample_sizes,
    parse_seed,
    resolve_seed,
    run_analysis,
    run_dependency_control_sweep,
    run_phase_kernel_diagnostics,
    run_sample_size_sweep,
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


def test_mi_bias_matches_first_order_formula() -> None:
    expected = 81 / (2 * 99_999 * np.log(2))
    assert mutual_information_bias_bits(99_999) == pytest.approx(expected)


def test_corrected_mi_reports_raw_bias_and_signed_result() -> None:
    values = np.tile(np.arange(1, 11), 20)
    metrics = corrected_mutual_information_lag1(values)
    assert metrics["corrected_bits"] == pytest.approx(
        metrics["raw_bits"] - metrics["bias_estimate_bits"]
    )
    assert metrics["corrected_nonnegative_bits"] >= 0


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


def test_explicit_default_controls_preserve_existing_results() -> None:
    default = SimulationConfig(model=ModelLevel.MODEL_2, n_spins=100, seed=31)
    explicit = SimulationConfig(
        model=ModelLevel.MODEL_2,
        n_spins=100,
        seed=31,
        player_order=PlayerOrder.FIXED_CYCLE,
        state_mode=StateMode.INHERIT,
    )
    first = simulate(build_default_wheel(), build_default_players(), default)
    second = simulate(build_default_wheel(), build_default_players(), explicit)
    pd.testing.assert_frame_equal(first, second)


def test_random_player_and_reset_controls_are_reproducible() -> None:
    config = SimulationConfig(
        model=ModelLevel.MODEL_2,
        n_spins=100,
        seed=88,
        player_order=PlayerOrder.RANDOM,
        state_mode=StateMode.RESET_UNIFORM,
    )
    first = simulate(build_default_wheel(), build_default_players(), config)
    second = simulate(build_default_wheel(), build_default_players(), config)
    pd.testing.assert_frame_equal(first, second)
    inherited = first["result_turn"].to_numpy()[:-1]
    next_starts = first["start_turn"].to_numpy()[1:]
    assert not np.allclose(inherited, next_starts)


def test_sector_center_reset_uses_only_sector_centers() -> None:
    config = SimulationConfig(
        model=ModelLevel.MODEL_2,
        n_spins=100,
        seed=89,
        state_mode=StateMode.RESET_SECTOR_UNIFORM,
    )
    results = simulate(build_default_wheel(), build_default_players(), config)
    centers = {
        LifeGameSpinner.sector_to_turn(sector) for sector in range(1, 11)
    }
    assert set(results["start_turn"]).issubset(centers)


def test_phase_analysis_reduces_turns_and_detects_uniform_grid() -> None:
    phases = fractional_turns(np.array([-0.25, 1.25, 2.5]))
    assert np.allclose(phases, [0.75, 0.25, 0.5])
    grid = (np.arange(100, dtype=float) + 0.5) / 100
    histogram = phase_histogram(grid, n_bins=10)
    assert np.allclose(histogram["probability"], 0.1)
    harmonics = phase_harmonics(grid, max_harmonic=3)
    assert np.all(harmonics["amplitude"].to_numpy() < 1e-12)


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


def test_seed_parsing_and_fixed_resolution() -> None:
    assert parse_seed("42") == 42
    assert parse_seed("random") == "random"
    assert resolve_seed(42) == 42
    generated = resolve_seed("random")
    assert isinstance(generated, int)
    assert 0 <= generated < 2**63


def test_sample_size_parser_preserves_order_and_removes_duplicates() -> None:
    assert parse_sample_sizes("100, 300,100") == [100, 300]


def test_sweep_seed_schedule_is_reproducible() -> None:
    first = build_sweep_seed_schedule(123, [20, 50], 3)
    second = build_sweep_seed_schedule(123, [20, 50], 3)
    pd.testing.assert_frame_equal(first, second)
    assert first["seed"].nunique() == len(first)
    assert len(first) == 2 * 3 * 4


def test_control_seed_schedule_is_reproducible() -> None:
    first = build_control_seed_schedule(456, [30, 60], 2)
    second = build_control_seed_schedule(456, [30, 60], 2)
    pd.testing.assert_frame_equal(first, second)
    assert first["seed"].nunique() == len(first)
    assert len(first) == 2 * 2 * 2 * 4


def test_phase_diagnostic_seed_schedule_is_reproducible() -> None:
    first = build_phase_diagnostic_seed_schedule(789, [30, 60], 2)
    second = build_phase_diagnostic_seed_schedule(789, [30, 60], 2)
    pd.testing.assert_frame_equal(first, second)
    assert first["seed"].nunique() == len(first)
    assert len(first) == 2 * 2 * 7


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


def test_sample_size_sweep_writes_replayable_report(tmp_path: Path) -> None:
    config = SimulationConfig(model=ModelLevel.MODEL_3, n_spins=20, seed=55)
    summary = run_sample_size_sweep(
        build_default_wheel(),
        build_default_players(),
        config,
        sample_sizes=[20, 40],
        n_replicates=2,
        output_root=tmp_path,
        mi_equivalence_threshold_bits=10.0,
        deviation_equivalence_threshold=0.5,
    )
    assert len(summary) == 8
    assert summary["mi_equivalent"].all()
    assert summary["deviation_equivalent"].all()
    assert (tmp_path / "seed_manifest.csv").exists()
    assert (tmp_path / "experiment_manifest.json").exists()
    assert (tmp_path / "sweep_results.csv").exists()
    assert (tmp_path / "sweep_summary.csv").exists()
    assert (tmp_path / "sweep.png").exists()
    assert (tmp_path / "sweep_high_n.png").exists()
    report = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Repeated sample-size experiment" in report
    assert "data:image/png;base64," in report


def test_dependency_control_sweep_writes_report(tmp_path: Path) -> None:
    config = SimulationConfig(model=ModelLevel.MODEL_3, n_spins=20, seed=91)
    summary = run_dependency_control_sweep(
        build_default_wheel(),
        build_default_players(),
        config,
        sample_sizes=[20, 40],
        n_replicates=2,
        output_root=tmp_path,
    )
    assert len(summary) == 2 * 2 * 4
    assert set(summary["condition"]) == {
        "fixed_inherit",
        "random_inherit",
        "fixed_reset",
        "random_reset",
    }
    assert (tmp_path / "control_manifest.json").exists()
    assert (tmp_path / "control_seed_manifest.csv").exists()
    assert (tmp_path / "control_results.csv").exists()
    assert (tmp_path / "control_summary.csv").exists()
    assert (tmp_path / "control_mi.png").exists()
    report = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Dependency cause controls" in report
    assert "data:image/png;base64," in report


def test_phase_kernel_diagnostics_write_research_report(tmp_path: Path) -> None:
    config = SimulationConfig(model=ModelLevel.MODEL_3, n_spins=20, seed=92)
    summary = run_phase_kernel_diagnostics(
        build_default_wheel(),
        build_default_players(),
        config,
        sample_sizes=[20, 40],
        n_replicates=2,
        output_root=tmp_path,
        phase_bins=10,
        max_harmonic=3,
    )
    assert len(summary) == 2 * 7
    assert set(summary["condition"]) == {
        "inherit",
        "reset_continuous",
        "reset_sector_centers",
    }
    for filename in (
        "phase_manifest.json",
        "phase_seed_manifest.csv",
        "phase_results.csv",
        "phase_summary.csv",
        "phase_histograms.csv",
        "phase_harmonics.csv",
        "phase_kernel.png",
        "phase_harmonics.png",
        "phase_reset_mi.png",
        "report.html",
    ):
        assert (tmp_path / filename).exists()
    report = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "Fractional-turn phase-kernel diagnostics" in report
    assert "Player-order controls falsified" in report
    assert "data:image/png;base64," in report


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
