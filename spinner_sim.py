from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spinner_progress import (
    ConsoleProgress,
    ProgressCallback,
    emit_progress,
    progress_stride,
)
from spinner_report import (
    open_report,
    write_comparison_report,
    write_model_report,
)

try:
    from scipy.stats import chisquare
except ImportError:
    chisquare = None


# ============================================================
# Constants / angular convention
# ============================================================

N_SECTORS = 10

# IMPORTANT:
# All angular quantities are represented in turns.
#
#   1.0 turn = one complete revolution
#   0.25 turn = 90 degrees
#   0.50 turn = 180 degrees
#   0.75 turn = 270 degrees
#
# Angular velocity:
#   turns / second
#
# Angular acceleration/deceleration:
#   turns / second^2
#
# Radians are intentionally not used internally.


def stopping_distance_turns(
    omega_turns_per_s: float,
    friction_turns_per_s2: float,
) -> float:
    """Return stopping distance for constant angular deceleration."""

    if omega_turns_per_s < 0:
        raise ValueError("omega_turns_per_s must be >= 0")
    if friction_turns_per_s2 <= 0:
        raise ValueError("friction_turns_per_s2 must be > 0")
    return omega_turns_per_s**2 / (2.0 * friction_turns_per_s2)


# ============================================================
# Model definitions
# ============================================================

class ModelLevel(str, Enum):
    """
    Increasingly realistic simulation models.

    MODEL_0:
        Ideal independent uniform random numbers 1..10.

    MODEL_1:
        Stateful angular position.
        Shared spin-strength distribution.
        Shared friction distribution.

    MODEL_2:
        MODEL_1 + player-specific spin-strength distributions.

    MODEL_3:
        MODEL_2 + sector-specific stopping bias.
    """

    MODEL_0 = "model0"
    MODEL_1 = "model1"
    MODEL_2 = "model2"
    MODEL_3 = "model3"


@dataclass(frozen=True)
class Player:
    name: str

    # Initial angular velocity [turns/s]
    omega_mean: float
    omega_sd: float

    # +1 = forward direction
    # -1 = reverse direction
    direction: int = 1

    def __post_init__(self):
        if self.omega_mean <= 0:
            raise ValueError("omega_mean must be > 0")

        if self.omega_sd < 0:
            raise ValueError("omega_sd must be >= 0")

        if self.direction not in (-1, 1):
            raise ValueError("direction must be +1 or -1")


@dataclass
class Wheel:
    # Angular deceleration [turns/s^2]
    friction_mean: float = 6.0
    friction_sd: float = 0.4

    # Relative stopping tendency for sectors 1..10.
    #
    # 1.0 = nominal
    # >1.0 = slightly easier to stop there
    # <1.0 = slightly harder to stop there
    sector_bias: np.ndarray = field(
        default_factory=lambda: np.ones(N_SECTORS, dtype=float)
    )

    # Local stopper capture probabilities before sector bias is applied.
    #
    # Example:
    # 5% probability of falling to previous sector,
    # 90% to nominal sector,
    # 5% to next sector.
    stopper_kernel: tuple[float, float, float] = (0.05, 0.90, 0.05)

    def __post_init__(self):
        self.sector_bias = np.asarray(self.sector_bias, dtype=float)

        if self.friction_mean <= 0:
            raise ValueError("friction_mean must be > 0")

        if self.friction_sd < 0:
            raise ValueError("friction_sd must be >= 0")

        if self.sector_bias.shape != (N_SECTORS,):
            raise ValueError(
                f"sector_bias must have shape ({N_SECTORS},)"
            )

        if np.any(self.sector_bias <= 0):
            raise ValueError("all sector_bias values must be > 0")

        if len(self.stopper_kernel) != 3:
            raise ValueError("stopper_kernel must contain 3 values")

        if any(x < 0 for x in self.stopper_kernel):
            raise ValueError("stopper_kernel values must be >= 0")

        kernel_sum = sum(self.stopper_kernel)

        if kernel_sum <= 0:
            raise ValueError("stopper_kernel must have positive total weight")

        self.stopper_kernel = tuple(
            x / kernel_sum for x in self.stopper_kernel
        )


@dataclass
class SimulationConfig:
    model: ModelLevel = ModelLevel.MODEL_3

    n_spins: int = 100_000
    initial_sector: int = 1
    seed: int = 42

    # Used by MODEL_1, where all players share one distribution.
    shared_omega_mean: float = 6.0
    shared_omega_sd: float = 0.6

    def __post_init__(self):
        if self.n_spins <= 0:
            raise ValueError("n_spins must be > 0")

        if not 1 <= self.initial_sector <= N_SECTORS:
            raise ValueError(
                f"initial_sector must be in 1..{N_SECTORS}"
            )

        if self.shared_omega_mean <= 0:
            raise ValueError("shared_omega_mean must be > 0")

        if self.shared_omega_sd < 0:
            raise ValueError("shared_omega_sd must be >= 0")


# ============================================================
# Spinner
# ============================================================

class LifeGameSpinner:
    """
    Stateful physical-ish spinner model.

    Angular state is always stored in turns in [0, 1).
    """

    def __init__(
        self,
        wheel: Wheel,
        config: SimulationConfig,
    ):
        self.wheel = wheel
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        self.theta = self.sector_to_turn(
            config.initial_sector
        )

    @staticmethod
    def normalize_turn(theta: float) -> float:
        """
        Normalize arbitrary angular position to [0, 1).
        """
        return theta % 1.0

    @staticmethod
    def sector_to_turn(sector: int) -> float:
        """
        Map sector number 1..10 to its center position in turns.

        Sector 1 center:
            0.05 turn

        Sector 10 center:
            0.95 turn
        """
        if not 1 <= sector <= N_SECTORS:
            raise ValueError(
                f"sector must be in 1..{N_SECTORS}"
            )

        return (sector - 0.5) / N_SECTORS

    @staticmethod
    def turn_to_sector(theta: float) -> int:
        """
        Map turn position to sector number 1..10.
        """
        theta = theta % 1.0
        return int(theta * N_SECTORS) + 1

    def sample_positive_normal(
        self,
        mean: float,
        sd: float,
        minimum: float = 1e-6,
    ) -> float:
        """
        Sample normal distribution and clamp to positive domain.

        This is intentionally simple for the first model.
        A truncated-normal distribution could replace it later.
        """
        if sd == 0:
            return max(mean, minimum)

        value = self.rng.normal(mean, sd)
        return max(float(value), minimum)

    def sample_friction(self) -> float:
        """
        Angular deceleration in turns/s^2.
        """
        return self.sample_positive_normal(
            self.wheel.friction_mean,
            self.wheel.friction_sd,
        )

    def sample_omega(
        self,
        player: Player,
    ) -> float:
        """
        Initial angular velocity in turns/s.

        MODEL_1 uses shared parameters.
        MODEL_2 and MODEL_3 use player-specific parameters.
        """
        if self.config.model == ModelLevel.MODEL_1:
            mean = self.config.shared_omega_mean
            sd = self.config.shared_omega_sd

        else:
            mean = player.omega_mean
            sd = player.omega_sd

        return self.sample_positive_normal(mean, sd)

    def apply_sector_bias(
        self,
        raw_sector: int,
    ) -> int:
        """
        Approximate stopper/clicker interaction.

        Candidate sectors:
            previous / nominal / next

        Base capture probability is supplied by stopper_kernel.

        Each candidate is then multiplied by its sector-specific
        stopping bias.

        This is deliberately a phenomenological model rather than
        a detailed tooth-by-tooth mechanical model.
        """
        previous_sector = (
            (raw_sector - 2) % N_SECTORS
        ) + 1

        next_sector = (
            raw_sector % N_SECTORS
        ) + 1

        candidates = np.array(
            [
                previous_sector,
                raw_sector,
                next_sector,
            ],
            dtype=int,
        )

        kernel = np.asarray(
            self.wheel.stopper_kernel,
            dtype=float,
        )

        bias = np.array(
            [
                self.wheel.sector_bias[s - 1]
                for s in candidates
            ],
            dtype=float,
        )

        weights = kernel * bias
        weights /= weights.sum()

        return int(
            self.rng.choice(
                candidates,
                p=weights,
            )
        )

    def spin_uniform(
        self,
        player: Player,
    ) -> dict:
        """
        MODEL_0:
        ideal independent uniform random result.

        The physical angular state has no causal influence.
        """
        start_sector = self.turn_to_sector(self.theta)

        result = int(
            self.rng.integers(
                low=1,
                high=N_SECTORS + 1,
            )
        )

        self.theta = self.sector_to_turn(result)

        return {
            "player": player.name,
            "start_turn": self.sector_to_turn(start_sector),
            "start_sector": start_sector,
            "omega_turns_per_s": np.nan,
            "friction_turns_per_s2": np.nan,
            "delta_turns": np.nan,
            "raw_turn": self.theta,
            "raw_sector": result,
            "result_turn": self.theta,
            "result": result,
        }

    def spin_physical(
        self,
        player: Player,
    ) -> dict:
        """
        MODEL_1 .. MODEL_3.

        Constant angular deceleration model:

            omega_final^2
              = omega_initial^2 - 2 * alpha * delta_turns

        At rest:

            omega_final = 0

        therefore:

            delta_turns
              = omega_initial^2 / (2 * alpha)

        No radians are required.
        """
        start_turn = self.theta
        start_sector = self.turn_to_sector(start_turn)

        omega0 = self.sample_omega(player)
        alpha = self.sample_friction()

        delta_turns = stopping_distance_turns(omega0, alpha)

        signed_delta_turns = (
            player.direction
            * delta_turns
        )

        raw_turn = self.normalize_turn(
            start_turn + signed_delta_turns
        )

        raw_sector = self.turn_to_sector(raw_turn)

        if self.config.model == ModelLevel.MODEL_3:
            result = self.apply_sector_bias(raw_sector)

            # After the clicker settles, use the center of the
            # captured sector as the next initial state.
            result_turn = self.sector_to_turn(result)

        else:
            result = raw_sector
            result_turn = raw_turn

        self.theta = result_turn

        return {
            "player": player.name,
            "start_turn": start_turn,
            "start_sector": start_sector,
            "omega_turns_per_s": omega0,
            "friction_turns_per_s2": alpha,
            "delta_turns": signed_delta_turns,
            "raw_turn": raw_turn,
            "raw_sector": raw_sector,
            "result_turn": result_turn,
            "result": result,
        }

    def spin(
        self,
        player: Player,
    ) -> dict:
        if self.config.model == ModelLevel.MODEL_0:
            return self.spin_uniform(player)

        return self.spin_physical(player)


# ============================================================
# Simulation
# ============================================================

def simulate(
    wheel: Wheel,
    players: list[Player],
    config: SimulationConfig,
    progress_callback: ProgressCallback | None = None,
) -> pd.DataFrame:
    if not players:
        raise ValueError("players must not be empty")

    spinner = LifeGameSpinner(
        wheel=wheel,
        config=config,
    )

    records: list[dict] = []

    model_name = config.model.value
    stride = progress_stride(config.n_spins)
    emit_progress(
        progress_callback,
        phase="spins",
        completed=0,
        total=config.n_spins,
        model=model_name,
    )

    for spin_index in range(config.n_spins):
        player = players[
            spin_index % len(players)
        ]

        record = spinner.spin(player)

        record["spin"] = spin_index + 1
        record["model"] = config.model.value

        records.append(record)

        completed = spin_index + 1
        if completed % stride == 0 or completed == config.n_spins:
            emit_progress(
                progress_callback,
                phase="spins",
                completed=completed,
                total=config.n_spins,
                model=model_name,
            )

    columns = [
        "spin",
        "model",
        "player",
        "start_turn",
        "start_sector",
        "omega_turns_per_s",
        "friction_turns_per_s2",
        "delta_turns",
        "raw_turn",
        "raw_sector",
        "result_turn",
        "result",
    ]

    return pd.DataFrame(
        records,
        columns=columns,
    )


# ============================================================
# Statistics
# ============================================================

def overall_distribution(
    df: pd.DataFrame,
) -> pd.DataFrame:
    counts = (
        df["result"]
        .value_counts()
        .reindex(
            range(1, N_SECTORS + 1),
            fill_value=0,
        )
        .sort_index()
    )

    total = int(counts.sum())

    result = pd.DataFrame(
        {
            "sector": counts.index,
            "count": counts.values,
            "probability": counts.values / total,
            "expected_probability": 1.0 / N_SECTORS,
        }
    )

    result["deviation"] = (
        result["probability"]
        - result["expected_probability"]
    )

    return result


def player_distribution(
    df: pd.DataFrame,
) -> pd.DataFrame:
    grouped = (
        df.groupby(
            ["player", "result"]
        )
        .size()
        .rename("count")
        .reset_index()
    )

    all_players = sorted(
        df["player"].unique()
    )

    full_index = pd.MultiIndex.from_product(
        [
            all_players,
            range(1, N_SECTORS + 1),
        ],
        names=[
            "player",
            "result",
        ],
    )

    grouped = (
        grouped.set_index(
            ["player", "result"]
        )
        .reindex(
            full_index,
            fill_value=0,
        )
        .reset_index()
    )

    grouped["total"] = (
        grouped.groupby("player")["count"]
        .transform("sum")
    )

    grouped["probability"] = (
        grouped["count"]
        / grouped["total"]
    )

    return grouped


def transition_matrix(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Estimate:

        P(X[n+1] = j | X[n] = i)
    """
    current = df["result"].to_numpy()[:-1]
    nxt = df["result"].to_numpy()[1:]

    matrix = np.zeros(
        (N_SECTORS, N_SECTORS),
        dtype=float,
    )

    for i, j in zip(current, nxt):
        matrix[i - 1, j - 1] += 1

    row_sums = matrix.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix),
        where=row_sums != 0,
    )

    return pd.DataFrame(
        normalized,
        index=range(1, N_SECTORS + 1),
        columns=range(1, N_SECTORS + 1),
    )


def player_transition_matrix(
    df: pd.DataFrame,
    player_name: str,
) -> pd.DataFrame:
    """
    Conditional transition matrix:

        P(X[n+1] | X[n], player[n+1])

    i.e. transitions where the NEXT spin is performed
    by the specified player.
    """
    if len(df) < 2:
        return pd.DataFrame(
            np.zeros((N_SECTORS, N_SECTORS)),
            index=range(1, N_SECTORS + 1),
            columns=range(1, N_SECTORS + 1),
        )

    previous_result = (
        df["result"]
        .shift(1)
    )

    subset = df.loc[
        df["player"] == player_name,
        ["result"],
    ].copy()

    subset["previous"] = previous_result.loc[
        subset.index
    ]

    subset = subset.dropna()

    matrix = np.zeros(
        (N_SECTORS, N_SECTORS),
        dtype=float,
    )

    for row in subset.itertuples():
        i = int(row.previous) - 1
        j = int(row.result) - 1
        matrix[i, j] += 1

    row_sums = matrix.sum(
        axis=1,
        keepdims=True,
    )

    matrix = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix),
        where=row_sums != 0,
    )

    return pd.DataFrame(
        matrix,
        index=range(1, N_SECTORS + 1),
        columns=range(1, N_SECTORS + 1),
    )


def chi_square_uniform(
    df: pd.DataFrame,
) -> dict:
    counts = (
        df["result"]
        .value_counts()
        .reindex(
            range(1, N_SECTORS + 1),
            fill_value=0,
        )
        .sort_index()
        .to_numpy()
    )

    expected = np.full(
        N_SECTORS,
        len(df) / N_SECTORS,
        dtype=float,
    )

    if chisquare is not None:
        statistic, p_value = chisquare(
            counts,
            expected,
        )

        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "scipy_available": True,
        }

    # Statistic still computable without scipy.
    statistic = float(
        np.sum(
            (counts - expected) ** 2
            / expected
        )
    )

    return {
        "statistic": statistic,
        "p_value": None,
        "scipy_available": False,
    }


def autocorrelation(
    values: Iterable[int],
    max_lag: int = 20,
) -> pd.DataFrame:
    """
    Numerical autocorrelation of sector labels.

    This treats sector numbers as numerical labels, so it is a
    simple diagnostic rather than a complete circular-statistics
    treatment.
    """
    x = np.asarray(
        list(values),
        dtype=float,
    )

    x = x - x.mean()

    variance = np.dot(x, x)

    rows = []

    for lag in range(1, max_lag + 1):
        if lag >= len(x) or variance == 0:
            corr = np.nan
        else:
            corr = float(
                np.dot(
                    x[:-lag],
                    x[lag:],
                )
                / variance
            )

        rows.append(
            {
                "lag": lag,
                "autocorrelation": corr,
            }
        )

    return pd.DataFrame(rows)


def mutual_information_lag1(
    values: Iterable[int],
) -> float:
    """
    Estimate lag-1 mutual information:

        I(X[n]; X[n+1])

    in bits.

    For an ideal independent spinner and infinite samples:
        I = 0

    Finite samples produce a small positive estimation bias.
    """
    x = np.asarray(
        list(values),
        dtype=int,
    )

    if len(x) < 2:
        return float("nan")

    a = x[:-1] - 1
    b = x[1:] - 1

    joint = np.zeros(
        (N_SECTORS, N_SECTORS),
        dtype=float,
    )

    for i, j in zip(a, b):
        joint[i, j] += 1

    joint /= joint.sum()

    p_a = joint.sum(
        axis=1,
        keepdims=True,
    )

    p_b = joint.sum(
        axis=0,
        keepdims=True,
    )

    independent = p_a @ p_b

    mask = (
        (joint > 0)
        & (independent > 0)
    )

    mi = np.sum(
        joint[mask]
        * np.log2(
            joint[mask]
            / independent[mask]
        )
    )

    return float(mi)


def bootstrap_distribution_ci(
    df: pd.DataFrame,
    n_bootstrap: int = 2_000,
    confidence: float = 0.95,
    seed: int = 12345,
    progress_callback: ProgressCallback | None = None,
    model: str | None = None,
) -> pd.DataFrame:
    """
    Non-parametric bootstrap confidence intervals for
    sector probabilities.

    NOTE:
    This ordinary bootstrap treats observations as IID.

    For strongly state-dependent data, block bootstrap is a
    potential future improvement.
    """
    rng = np.random.default_rng(seed)

    values = df["result"].to_numpy()
    n = len(values)

    samples = np.empty(
        (n_bootstrap, N_SECTORS),
        dtype=float,
    )

    stride = progress_stride(n_bootstrap)
    emit_progress(
        progress_callback,
        phase="bootstrap",
        completed=0,
        total=n_bootstrap,
        model=model,
    )

    for b in range(n_bootstrap):
        bootstrap_sample = rng.choice(
            values,
            size=n,
            replace=True,
        )

        counts = np.bincount(
            bootstrap_sample,
            minlength=N_SECTORS + 1,
        )[1:]

        samples[b] = counts / n

        completed = b + 1
        if completed % stride == 0 or completed == n_bootstrap:
            emit_progress(
                progress_callback,
                phase="bootstrap",
                completed=completed,
                total=n_bootstrap,
                model=model,
            )

    alpha = 1.0 - confidence

    lower = np.quantile(
        samples,
        alpha / 2,
        axis=0,
    )

    upper = np.quantile(
        samples,
        1 - alpha / 2,
        axis=0,
    )

    estimate = (
        df["result"]
        .value_counts(normalize=True)
        .reindex(
            range(1, N_SECTORS + 1),
            fill_value=0,
        )
        .sort_index()
        .to_numpy()
    )

    return pd.DataFrame(
        {
            "sector": range(1, N_SECTORS + 1),
            "probability": estimate,
            "ci_lower": lower,
            "ci_upper": upper,
        }
    )


# ============================================================
# Plotting
# ============================================================

def save_distribution_plot(
    distribution: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        distribution["sector"],
        distribution["probability"],
    )

    ax.axhline(
        1.0 / N_SECTORS,
        linestyle="--",
        label="Ideal uniform probability",
    )

    ax.set_xlabel("Sector")
    ax.set_ylabel("Probability")
    ax.set_title("Spinner result distribution")
    ax.set_xticks(
        range(1, N_SECTORS + 1)
    )

    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=160,
    )
    plt.close(fig)


def save_transition_plot(
    matrix: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    image = ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
    )

    ax.set_xlabel("Next result")
    ax.set_ylabel("Current result")

    ax.set_title(
        "Transition matrix P(next | current)"
    )

    ax.set_xticks(
        range(N_SECTORS)
    )

    ax.set_xticklabels(
        range(1, N_SECTORS + 1)
    )

    ax.set_yticks(
        range(N_SECTORS)
    )

    ax.set_yticklabels(
        range(1, N_SECTORS + 1)
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Probability",
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
    )

    plt.close(fig)


def save_transition_deviation_plot(
    matrix: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot P(next | current) minus the independent-uniform reference."""

    deviation = matrix.to_numpy() - (1.0 / N_SECTORS)
    limit = max(float(np.abs(deviation).max()), 1e-12)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(
        deviation,
        aspect="auto",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )
    ax.set_xlabel("Next result")
    ax.set_ylabel("Current result")
    ax.set_title("Transition deviation from independent uniform")
    ax.set_xticks(range(N_SECTORS))
    ax.set_xticklabels(range(1, N_SECTORS + 1))
    ax.set_yticks(range(N_SECTORS))
    ax.set_yticklabels(range(1, N_SECTORS + 1))
    fig.colorbar(image, ax=ax, label="P(next | current) - 0.1")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_autocorrelation_plot(
    acf: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        acf["lag"],
        acf["autocorrelation"],
    )

    ax.axhline(
        0.0,
        linewidth=1,
    )

    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")

    ax.set_title(
        "Result autocorrelation"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
    )

    plt.close(fig)


def save_model_comparison_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].bar(
        summary["model"],
        summary["lag1_mutual_information_bits"],
    )
    axes[0].set_title("Lag-1 mutual information")
    axes[0].set_ylabel("Bits")

    axes[1].bar(
        summary["model"],
        summary["max_abs_sector_probability_deviation"],
    )
    axes[1].set_title("Maximum sector probability deviation")
    axes[1].set_ylabel("|P(sector) - 0.1|")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


# ============================================================
# Reporting
# ============================================================

def run_analysis(
    df: pd.DataFrame,
    output_dir: Path,
    progress_callback: ProgressCallback | None = None,
    n_bootstrap: int = 2_000,
) -> dict:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_name = str(df["model"].iloc[0]) if not df.empty else None
    analysis_steps = 5
    emit_progress(
        progress_callback,
        phase="analysis",
        completed=0,
        total=analysis_steps,
        model=model_name,
        detail="statistics",
    )

    distribution = overall_distribution(df)
    players = player_distribution(df)
    transitions = transition_matrix(df)
    acf = autocorrelation(
        df["result"],
        max_lag=20,
    )
    emit_progress(
        progress_callback,
        phase="analysis",
        completed=1,
        total=analysis_steps,
        model=model_name,
        detail="bootstrap confidence intervals",
    )

    bootstrap_ci = bootstrap_distribution_ci(
        df,
        n_bootstrap=n_bootstrap,
        progress_callback=progress_callback,
        model=model_name,
    )

    chi2 = chi_square_uniform(df)

    mi = mutual_information_lag1(
        df["result"]
    )
    emit_progress(
        progress_callback,
        phase="analysis",
        completed=2,
        total=analysis_steps,
        model=model_name,
        detail="writing tables",
    )

    distribution.to_csv(
        output_dir / "distribution.csv",
        index=False,
    )

    players.to_csv(
        output_dir / "player_distribution.csv",
        index=False,
    )

    transitions.to_csv(
        output_dir / "transition_matrix.csv",
    )

    acf.to_csv(
        output_dir / "autocorrelation.csv",
        index=False,
    )

    bootstrap_ci.to_csv(
        output_dir / "bootstrap_ci.csv",
        index=False,
    )

    for player_name in sorted(
        df["player"].unique()
    ):
        matrix = player_transition_matrix(
            df,
            player_name,
        )

        safe_name = (
            str(player_name)
            .replace("/", "_")
            .replace("\\", "_")
            .replace(" ", "_")
        )

        matrix.to_csv(
            output_dir
            / f"transition_{safe_name}.csv"
        )

    emit_progress(
        progress_callback,
        phase="analysis",
        completed=3,
        total=analysis_steps,
        model=model_name,
        detail="rendering plots",
    )

    save_distribution_plot(
        distribution,
        output_dir / "distribution.png",
    )

    save_transition_plot(
        transitions,
        output_dir / "transition_matrix.png",
    )

    save_transition_deviation_plot(
        transitions,
        output_dir / "transition_deviation.png",
    )

    save_autocorrelation_plot(
        acf,
        output_dir / "autocorrelation.png",
    )

    summary = {
        "n_spins": len(df),
        "lag1_mutual_information_bits": mi,
        "chi_square_statistic": chi2["statistic"],
        "chi_square_p_value": chi2["p_value"],
    }

    pd.DataFrame(
        [summary]
    ).to_csv(
        output_dir / "summary.csv",
        index=False,
    )

    emit_progress(
        progress_callback,
        phase="analysis",
        completed=4,
        total=analysis_steps,
        model=model_name,
        detail="building HTML report",
    )

    report_path = write_model_report(
        output_dir,
        model=model_name or "unknown model",
        n_spins=len(df),
        distribution=distribution,
        player_distribution=players,
        transition_matrix=transitions,
        chi_square=chi2,
        mutual_information_bits=mi,
    )

    emit_progress(
        progress_callback,
        phase="analysis",
        completed=analysis_steps,
        total=analysis_steps,
        model=model_name,
        detail="complete",
    )

    return {
        "distribution": distribution,
        "player_distribution": players,
        "transition_matrix": transitions,
        "autocorrelation": acf,
        "bootstrap_ci": bootstrap_ci,
        "chi_square": chi2,
        "mutual_information_bits": mi,
        "report_path": report_path,
    }


# ============================================================
# Comparison experiment
# ============================================================

def run_model_comparison(
    wheel: Wheel,
    players: list[Player],
    base_config: SimulationConfig,
    output_root: Path,
    progress_callback: ProgressCallback | None = None,
    n_bootstrap: int = 2_000,
) -> pd.DataFrame:
    """
    Run MODEL_0 through MODEL_3 using the same nominal
    number of spins and seed.

    Outputs each model into its own directory.
    """
    summary_rows = []

    for model in ModelLevel:
        config = SimulationConfig(
            model=model,
            n_spins=base_config.n_spins,
            initial_sector=base_config.initial_sector,
            seed=base_config.seed,
            shared_omega_mean=base_config.shared_omega_mean,
            shared_omega_sd=base_config.shared_omega_sd,
        )

        df = simulate(
            wheel=wheel,
            players=players,
            config=config,
            progress_callback=progress_callback,
        )

        model_dir = (
            output_root
            / model.value
        )

        model_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        emit_progress(
            progress_callback,
            phase="output",
            completed=0,
            total=1,
            model=model.value,
            detail="writing spins.csv",
        )
        df.to_csv(
            model_dir / "spins.csv",
            index=False,
        )
        emit_progress(
            progress_callback,
            phase="output",
            completed=1,
            total=1,
            model=model.value,
            detail="spins.csv written",
        )

        analysis = run_analysis(
            df,
            model_dir,
            progress_callback=progress_callback,
            n_bootstrap=n_bootstrap,
        )

        distribution = analysis["distribution"]

        max_abs_deviation = float(
            distribution["deviation"]
            .abs()
            .max()
        )

        summary_rows.append(
            {
                "model": model.value,
                "n_spins": len(df),
                "chi_square_statistic":
                    analysis["chi_square"]["statistic"],
                "chi_square_p_value":
                    analysis["chi_square"]["p_value"],
                "lag1_mutual_information_bits":
                    analysis["mutual_information_bits"],
                "max_abs_sector_probability_deviation":
                    max_abs_deviation,
            }
        )

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        output_root
        / "model_comparison.csv",
        index=False,
    )

    save_model_comparison_plot(
        summary,
        output_root / "model_comparison.png",
    )
    write_comparison_report(output_root, summary)

    return summary


# ============================================================
# Default experiment
# ============================================================

def build_default_players() -> list[Player]:
    """
    Illustrative parameters only.

    They are NOT experimentally measured values.
    """

    return [
        Player(
            name="A",
            omega_mean=6.0,
            omega_sd=0.45,
        ),
        Player(
            name="B",
            omega_mean=5.2,
            omega_sd=0.30,
        ),
        Player(
            name="C",
            omega_mean=6.8,
            omega_sd=0.80,
        ),
        Player(
            name="D",
            omega_mean=5.7,
            omega_sd=0.20,
        ),
    ]


def build_default_wheel() -> Wheel:
    """
    Example wheel with a very small sector-7 bias.

    This is illustrative only.
    """

    bias = np.ones(
        N_SECTORS,
        dtype=float,
    )

    # Sector 7 is 5% more attractive in the
    # phenomenological stopping model.
    bias[6] = 1.05

    return Wheel(
        friction_mean=6.0,
        friction_sd=0.35,
        sector_bias=bias,
        stopper_kernel=(
            0.05,
            0.90,
            0.05,
        ),
    )


# ============================================================
# CLI
# ============================================================

def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stateful Life Game spinner Monte Carlo simulation "
            "using turns rather than radians."
        )
    )

    parser.add_argument(
        "--spins",
        type=positive_int,
        default=100_000,
        help="Number of spins per model.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--initial-sector",
        type=int,
        default=1,
        choices=range(1, N_SECTORS + 1),
        help="Initial sector.",
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=[
            model.value
            for model in ModelLevel
        ],
        default=ModelLevel.MODEL_3.value,
        help="Model to run.",
    )

    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Run model0 through model3 and compare them.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("spinner_output"),
        help="Output directory.",
    )

    parser.add_argument(
        "--bootstrap-samples",
        type=positive_int,
        default=2_000,
        help="Number of bootstrap resamples per model.",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress updates (final results are still printed).",
    )

    parser.add_argument(
        "--open-report",
        action="store_true",
        help="Open the generated HTML report in the default browser.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    progress_callback = None if args.quiet else ConsoleProgress()

    players = build_default_players()
    wheel = build_default_wheel()

    base_config = SimulationConfig(
        model=ModelLevel(args.model),
        n_spins=args.spins,
        initial_sector=args.initial_sector,
        seed=args.seed,
        shared_omega_mean=6.0,
        shared_omega_sd=0.6,
    )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.compare_all:
        summary = run_model_comparison(
            wheel=wheel,
            players=players,
            base_config=base_config,
            output_root=args.output,
            progress_callback=progress_callback,
            n_bootstrap=args.bootstrap_samples,
        )

        print("\n=== Model comparison ===")
        print(
            summary.to_string(
                index=False
            )
        )

        print(
            f"\nOutputs written to: "
            f"{args.output.resolve()}"
        )

        report_path = args.output / "report.html"
        print(f"HTML report: {report_path.resolve()}")
        if args.open_report:
            open_report(report_path)

        return

    df = simulate(
        wheel=wheel,
        players=players,
        config=base_config,
        progress_callback=progress_callback,
    )

    emit_progress(
        progress_callback,
        phase="output",
        completed=0,
        total=1,
        model=base_config.model.value,
        detail="writing spins.csv",
    )
    df.to_csv(
        args.output / "spins.csv",
        index=False,
    )
    emit_progress(
        progress_callback,
        phase="output",
        completed=1,
        total=1,
        model=base_config.model.value,
        detail="spins.csv written",
    )

    analysis = run_analysis(
        df,
        args.output,
        progress_callback=progress_callback,
        n_bootstrap=args.bootstrap_samples,
    )

    print("\n=== Distribution ===")
    print(
        analysis["distribution"]
        .to_string(index=False)
    )

    print("\n=== Chi-square uniformity test ===")
    print(
        analysis["chi_square"]
    )

    print(
        "\n=== Lag-1 mutual information ==="
    )

    print(
        f"{analysis['mutual_information_bits']:.8f} bits"
    )

    print(
        f"\nOutputs written to: "
        f"{args.output.resolve()}"
    )

    report_path = analysis["report_path"]
    print(f"HTML report: {report_path.resolve()}")
    if args.open_report:
        open_report(report_path)


if __name__ == "__main__":
    main()
