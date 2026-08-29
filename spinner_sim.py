from __future__ import annotations

import argparse
import json
import math
import secrets
import time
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
from spinner_phase import phase_harmonics, phase_histogram
from spinner_report import (
    open_report,
    write_control_report,
    write_comparison_report,
    write_model_report,
    write_phase_kernel_report,
    write_sweep_report,
)

try:
    from scipy.stats import chi2 as chi2_distribution
    from scipy.stats import chisquare
except ImportError:
    chisquare = None
    chi2_distribution = None


# ============================================================
# Constants / angular convention
# ============================================================

N_SECTORS = 10
PLAYER_CONTROL_STREAM_ID = 1
STATE_CONTROL_STREAM_ID = 2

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


class PlayerOrder(str, Enum):
    FIXED_CYCLE = "fixed_cycle"
    RANDOM = "random"


class StateMode(str, Enum):
    INHERIT = "inherit"
    RESET_UNIFORM = "reset_uniform"
    RESET_SECTOR_UNIFORM = "reset_sector_uniform"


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

    player_order: PlayerOrder = PlayerOrder.FIXED_CYCLE
    state_mode: StateMode = StateMode.INHERIT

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
    player_rng = np.random.default_rng(
        np.random.SeedSequence([config.seed, PLAYER_CONTROL_STREAM_ID])
    )
    state_rng = np.random.default_rng(
        np.random.SeedSequence([config.seed, STATE_CONTROL_STREAM_ID])
    )
    stride = progress_stride(config.n_spins)
    emit_progress(
        progress_callback,
        phase="spins",
        completed=0,
        total=config.n_spins,
        model=model_name,
    )

    for spin_index in range(config.n_spins):
        if config.state_mode == StateMode.RESET_UNIFORM:
            spinner.theta = float(state_rng.random())
        elif config.state_mode == StateMode.RESET_SECTOR_UNIFORM:
            reset_sector = int(state_rng.integers(1, N_SECTORS + 1))
            spinner.theta = spinner.sector_to_turn(reset_sector)

        if config.player_order == PlayerOrder.RANDOM:
            player = players[int(player_rng.integers(0, len(players)))]
        else:
            player = players[spin_index % len(players)]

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


def mutual_information_bias_bits(n_pairs: int) -> float:
    """First-order plug-in MI bias for a 10 by 10 contingency table."""

    if n_pairs <= 0:
        return float("nan")
    degrees_of_freedom = (N_SECTORS - 1) ** 2
    return degrees_of_freedom / (2.0 * n_pairs * math.log(2.0))


def corrected_mutual_information_lag1(
    values: Iterable[int],
) -> dict[str, float]:
    x = np.asarray(list(values), dtype=int)
    raw = mutual_information_lag1(x)
    bias = mutual_information_bias_bits(len(x) - 1)
    corrected = raw - bias
    return {
        "raw_bits": raw,
        "bias_estimate_bits": bias,
        "corrected_bits": corrected,
        "corrected_nonnegative_bits": max(0.0, corrected),
    }


def transition_independence_test(
    values: Iterable[int],
) -> dict[str, float | int | None]:
    """Nominal likelihood-ratio test derived from lag-1 MI.

    Adjacent transition pairs overlap and can be state-dependent, so the
    chi-square p-value is a diagnostic rather than a final inferential result.
    """

    x = np.asarray(list(values), dtype=int)
    n_pairs = len(x) - 1
    if n_pairs <= 0:
        return {
            "statistic": float("nan"),
            "degrees_of_freedom": (N_SECTORS - 1) ** 2,
            "p_value": None,
        }

    mi = mutual_information_lag1(x)
    statistic = 2.0 * n_pairs * math.log(2.0) * mi
    degrees_of_freedom = (N_SECTORS - 1) ** 2
    p_value = None
    if chi2_distribution is not None:
        p_value = float(chi2_distribution.sf(statistic, degrees_of_freedom))

    return {
        "statistic": float(statistic),
        "degrees_of_freedom": degrees_of_freedom,
        "p_value": p_value,
    }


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

    positions = np.arange(len(summary))
    width = 0.38
    axes[0].bar(
        positions - width / 2,
        summary["lag1_mutual_information_bits"],
        width=width,
        label="Raw",
    )
    axes[0].bar(
        positions + width / 2,
        summary["lag1_mi_bias_corrected_bits"],
        width=width,
        label="Bias-corrected",
    )
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(summary["model"])
    axes[0].set_title("Lag-1 mutual information")
    axes[0].set_ylabel("Bits")
    axes[0].legend()

    axes[1].bar(
        summary["model"],
        summary["max_abs_sector_probability_deviation"],
    )
    axes[1].set_title("Maximum sector probability deviation")
    axes[1].set_ylabel("|P(sector) - 0.1|")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_sweep_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Visualize finite-sample decay and possible non-zero plateaus."""

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        (
            axes[0, 0],
            "raw_mi_mean",
            "raw_mi_ci_lower",
            "raw_mi_ci_upper",
            "Raw lag-1 mutual information",
            "Bits",
        ),
        (
            axes[0, 1],
            "corrected_mi_mean",
            "corrected_mi_ci_lower",
            "corrected_mi_ci_upper",
            "Bias-corrected lag-1 mutual information",
            "Bits",
        ),
        (
            axes[1, 0],
            "max_deviation_mean",
            "max_deviation_ci_lower",
            "max_deviation_ci_upper",
            "Maximum sector probability deviation",
            "|P(sector) - 0.1|",
        ),
    ]

    for ax, mean, lower, upper, title, ylabel in panels:
        for model, group in summary.groupby("model", sort=False):
            group = group.sort_values("sample_size")
            x = group["sample_size"].to_numpy(dtype=float)
            y = group[mean].to_numpy(dtype=float)
            lo = group[lower].to_numpy(dtype=float)
            hi = group[upper].to_numpy(dtype=float)
            ax.plot(x, y, marker="o", label=model)
            ax.fill_between(x, lo, hi, alpha=0.14)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("Spins per run")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

        if mean == "corrected_mi_mean" and "mi_equivalence_threshold_bits" in summary:
            threshold = float(summary["mi_equivalence_threshold_bits"].dropna().iloc[0])
            ax.axhline(threshold, linestyle="--", color="black", linewidth=1)
            ax.axhline(-threshold, linestyle="--", color="black", linewidth=1)
        if (
            mean == "max_deviation_mean"
            and "deviation_equivalence_threshold" in summary
        ):
            threshold = float(
                summary["deviation_equivalence_threshold"].dropna().iloc[0]
            )
            ax.axhline(threshold, linestyle="--", color="black", linewidth=1)

    rejection_ax = axes[1, 1]
    for model, group in summary.groupby("model", sort=False):
        group = group.sort_values("sample_size")
        rejection_ax.plot(
            group["sample_size"],
            group["chi_square_rejection_rate"],
            marker="o",
            label=model,
        )
    rejection_ax.axhline(0.05, linestyle="--", color="black", linewidth=1)
    rejection_ax.set_xscale("log")
    rejection_ax.set_ylim(-0.02, 1.02)
    rejection_ax.set_title("Uniformity-test rejection rate")
    rejection_ax.set_xlabel("Spins per run")
    rejection_ax.set_ylabel("Fraction with p < 0.05")
    rejection_ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_sweep_high_n_plot(
    summary: pd.DataFrame,
    output_path: Path,
    n_points: int = 3,
) -> None:
    """Zoom into the largest sample sizes where a small plateau may remain."""

    selected_sizes = sorted(summary["sample_size"].unique())[-n_points:]
    selected = summary[summary["sample_size"].isin(selected_sizes)]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model, group in selected.groupby("model", sort=False):
        group = group.sort_values("sample_size")
        x = group["sample_size"].to_numpy(dtype=float)
        mean = group["corrected_mi_mean"].to_numpy(dtype=float)
        lower = group["corrected_mi_ci_lower"].to_numpy(dtype=float)
        upper = group["corrected_mi_ci_upper"].to_numpy(dtype=float)
        ax.plot(x, mean, marker="o", label=model)
        ax.fill_between(x, lower, upper, alpha=0.16)

    ax.axhline(0.0, color="black", linewidth=0.9)
    if "mi_equivalence_threshold_bits" in selected:
        threshold = float(
            selected["mi_equivalence_threshold_bits"].dropna().iloc[0]
        )
        ax.axhline(threshold, linestyle="--", color="black", linewidth=1)
        ax.axhline(-threshold, linestyle="--", color="black", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Spins per run")
    ax.set_ylabel("Bias-corrected MI (bits)")
    ax.set_title("High-N zoom: residual dependence plateau")
    ax.grid(alpha=0.25)
    ax.legend()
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
    seed: int | None = None,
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

    mi_metrics = corrected_mutual_information_lag1(df["result"])
    mi = mi_metrics["raw_bits"]
    transition_test = transition_independence_test(df["result"])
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
        "seed": seed,
        "lag1_mutual_information_bits": mi,
        "lag1_mi_bias_estimate_bits": mi_metrics["bias_estimate_bits"],
        "lag1_mi_bias_corrected_bits": mi_metrics["corrected_bits"],
        "transition_g_statistic": transition_test["statistic"],
        "transition_g_degrees_of_freedom": transition_test["degrees_of_freedom"],
        "transition_g_nominal_p_value": transition_test["p_value"],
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
        mutual_information_bias_bits=mi_metrics["bias_estimate_bits"],
        corrected_mutual_information_bits=mi_metrics["corrected_bits"],
        transition_test=transition_test,
        seed=seed,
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
        "mutual_information": mi_metrics,
        "transition_independence": transition_test,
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
            player_order=base_config.player_order,
            state_mode=base_config.state_mode,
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
            seed=config.seed,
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
                "seed": config.seed,
                "chi_square_statistic":
                    analysis["chi_square"]["statistic"],
                "chi_square_p_value":
                    analysis["chi_square"]["p_value"],
                "lag1_mutual_information_bits":
                    analysis["mutual_information_bits"],
                "lag1_mi_bias_estimate_bits":
                    analysis["mutual_information"]["bias_estimate_bits"],
                "lag1_mi_bias_corrected_bits":
                    analysis["mutual_information"]["corrected_bits"],
                "transition_g_nominal_p_value":
                    analysis["transition_independence"]["p_value"],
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
# Repeated sample-size experiment
# ============================================================

def build_sweep_seed_schedule(
    master_seed: int,
    sample_sizes: list[int],
    n_replicates: int,
) -> pd.DataFrame:
    """Create deterministic independent child seeds for every model run."""

    if not sample_sizes or any(size <= 1 for size in sample_sizes):
        raise ValueError("sample sizes must contain integers greater than 1")
    if n_replicates <= 0:
        raise ValueError("n_replicates must be > 0")

    combinations = len(sample_sizes) * n_replicates * len(ModelLevel)
    children = np.random.SeedSequence(master_seed).spawn(combinations)
    rows = []
    child_index = 0
    for sample_size in sample_sizes:
        for replicate in range(1, n_replicates + 1):
            for model in ModelLevel:
                seed = int(
                    children[child_index].generate_state(1, dtype=np.uint64)[0]
                )
                rows.append(
                    {
                        "sample_size": sample_size,
                        "replicate": replicate,
                        "model": model.value,
                        "seed": seed,
                    }
                )
                child_index += 1
    return pd.DataFrame(rows)


def summarize_sweep(
    results: pd.DataFrame,
    *,
    mi_equivalence_threshold_bits: float | None = None,
    deviation_equivalence_threshold: float | None = None,
) -> pd.DataFrame:
    rows: list[dict] = []
    metric_names = {
        "raw_mi_bits": "raw_mi",
        "corrected_mi_bits": "corrected_mi",
        "max_abs_sector_probability_deviation": "max_deviation",
        "runtime_seconds": "runtime_seconds",
    }

    for (sample_size, model), group in results.groupby(
        ["sample_size", "model"],
        sort=True,
    ):
        row: dict[str, object] = {
            "sample_size": int(sample_size),
            "model": str(model),
            "n_replicates": len(group),
            "chi_square_rejection_rate": float(
                group["chi_square_reject_0_05"].mean()
            ),
        }
        for source, target in metric_names.items():
            values = group[source].astype(float)
            row[f"{target}_mean"] = float(values.mean())
            row[f"{target}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{target}_ci_lower"] = float(values.quantile(0.025))
            row[f"{target}_ci_upper"] = float(values.quantile(0.975))

        if mi_equivalence_threshold_bits is not None:
            row["mi_equivalence_threshold_bits"] = mi_equivalence_threshold_bits
            row["mi_equivalent"] = bool(
                row["corrected_mi_ci_lower"] > -mi_equivalence_threshold_bits
                and row["corrected_mi_ci_upper"] < mi_equivalence_threshold_bits
            )

        if deviation_equivalence_threshold is not None:
            row["deviation_equivalence_threshold"] = deviation_equivalence_threshold
            row["deviation_equivalent"] = bool(
                row["max_deviation_ci_upper"] < deviation_equivalence_threshold
            )

        rows.append(row)

    return pd.DataFrame(rows)


def run_sample_size_sweep(
    wheel: Wheel,
    players: list[Player],
    base_config: SimulationConfig,
    sample_sizes: list[int],
    n_replicates: int,
    output_root: Path,
    progress_callback: ProgressCallback | None = None,
    mi_equivalence_threshold_bits: float | None = None,
    deviation_equivalence_threshold: float | None = None,
) -> pd.DataFrame:
    """Repeat every model over increasing N to reveal decay or plateaus."""

    output_root.mkdir(parents=True, exist_ok=True)
    experiment_manifest = {
        "master_seed": base_config.seed,
        "seed_mode": (
            "independent child seed per model run via "
            "numpy.random.SeedSequence.spawn"
        ),
        "sample_sizes": sample_sizes,
        "n_replicates": n_replicates,
        "models": [model.value for model in ModelLevel],
        "initial_sector": base_config.initial_sector,
        "shared_omega_mean_turns_per_s": base_config.shared_omega_mean,
        "shared_omega_sd_turns_per_s": base_config.shared_omega_sd,
        "player_order": base_config.player_order.value,
        "state_mode": base_config.state_mode.value,
        "mi_equivalence_threshold_bits": mi_equivalence_threshold_bits,
        "deviation_equivalence_threshold": deviation_equivalence_threshold,
        "notes": (
            "Physical parameters are illustrative. The first-order MI bias "
            "approximation can be inaccurate for sparse 10x10 tables."
        ),
    }
    (output_root / "experiment_manifest.json").write_text(
        json.dumps(experiment_manifest, indent=2),
        encoding="utf-8",
    )
    schedule = build_sweep_seed_schedule(
        base_config.seed,
        sample_sizes,
        n_replicates,
    )
    schedule.to_csv(output_root / "seed_manifest.csv", index=False)

    total_runs = len(schedule)
    completed_runs = 0
    results_path = output_root / "sweep_results.csv"
    wrote_results_header = False
    emit_progress(
        progress_callback,
        phase="sweep",
        completed=0,
        total=total_runs,
        detail="starting repeated experiment",
    )

    rows: list[dict] = []
    for scheduled in schedule.itertuples(index=False):
        model = ModelLevel(scheduled.model)
        config = SimulationConfig(
            model=model,
            n_spins=int(scheduled.sample_size),
            initial_sector=base_config.initial_sector,
            seed=int(scheduled.seed),
            shared_omega_mean=base_config.shared_omega_mean,
            shared_omega_sd=base_config.shared_omega_sd,
            player_order=base_config.player_order,
            state_mode=base_config.state_mode,
        )
        started_at = time.perf_counter()
        df = simulate(wheel, players, config)
        runtime_seconds = time.perf_counter() - started_at

        distribution = overall_distribution(df)
        max_deviation = float(distribution["deviation"].abs().max())
        chi2 = chi_square_uniform(df)
        mi = corrected_mutual_information_lag1(df["result"])
        transition_test = transition_independence_test(df["result"])
        chi_square_p = chi2["p_value"]

        row = {
            "sample_size": config.n_spins,
            "replicate": int(scheduled.replicate),
            "model": model.value,
            "seed": config.seed,
            "raw_mi_bits": mi["raw_bits"],
            "mi_bias_estimate_bits": mi["bias_estimate_bits"],
            "corrected_mi_bits": mi["corrected_bits"],
            "corrected_nonnegative_mi_bits": mi[
                "corrected_nonnegative_bits"
            ],
            "max_abs_sector_probability_deviation": max_deviation,
            "chi_square_statistic": chi2["statistic"],
            "chi_square_p_value": chi_square_p,
            "chi_square_reject_0_05": bool(
                chi_square_p is not None and chi_square_p < 0.05
            ),
            "transition_g_statistic": transition_test["statistic"],
            "transition_g_nominal_p_value": transition_test["p_value"],
            "runtime_seconds": runtime_seconds,
        }
        rows.append(row)
        pd.DataFrame([row]).to_csv(
            results_path,
            mode="w" if not wrote_results_header else "a",
            header=not wrote_results_header,
            index=False,
        )
        wrote_results_header = True

        completed_runs += 1
        emit_progress(
            progress_callback,
            phase="sweep",
            completed=completed_runs,
            total=total_runs,
            model=model.value,
            detail=(
                f"N={config.n_spins:,} "
                f"replicate={scheduled.replicate}/{n_replicates}"
            ),
        )

    results = pd.DataFrame(rows)
    results.to_csv(results_path, index=False)

    summary = summarize_sweep(
        results,
        mi_equivalence_threshold_bits=mi_equivalence_threshold_bits,
        deviation_equivalence_threshold=deviation_equivalence_threshold,
    )
    summary.to_csv(output_root / "sweep_summary.csv", index=False)
    save_sweep_plot(summary, output_root / "sweep.png")
    save_sweep_high_n_plot(summary, output_root / "sweep_high_n.png")
    write_sweep_report(
        output_root,
        summary=summary,
        master_seed=base_config.seed,
        n_replicates=n_replicates,
        mi_equivalence_threshold_bits=mi_equivalence_threshold_bits,
        deviation_equivalence_threshold=deviation_equivalence_threshold,
    )
    return summary


# ============================================================
# Dependency cause controls
# ============================================================

CONTROL_CONDITIONS: tuple[
    tuple[str, PlayerOrder, StateMode],
    ...,
] = (
    ("fixed_inherit", PlayerOrder.FIXED_CYCLE, StateMode.INHERIT),
    ("random_inherit", PlayerOrder.RANDOM, StateMode.INHERIT),
    ("fixed_reset", PlayerOrder.FIXED_CYCLE, StateMode.RESET_UNIFORM),
    ("random_reset", PlayerOrder.RANDOM, StateMode.RESET_UNIFORM),
)

CONTROL_MODELS = (ModelLevel.MODEL_2, ModelLevel.MODEL_3)


def build_control_seed_schedule(
    master_seed: int,
    sample_sizes: list[int],
    n_replicates: int,
) -> pd.DataFrame:
    if not sample_sizes or any(size <= 1 for size in sample_sizes):
        raise ValueError("sample sizes must contain integers greater than 1")
    if n_replicates <= 0:
        raise ValueError("n_replicates must be > 0")

    total = (
        len(sample_sizes)
        * n_replicates
        * len(CONTROL_MODELS)
        * len(CONTROL_CONDITIONS)
    )
    children = np.random.SeedSequence(master_seed).spawn(total)
    rows = []
    child_index = 0
    for sample_size in sample_sizes:
        for replicate in range(1, n_replicates + 1):
            for model in CONTROL_MODELS:
                for condition, player_order, state_mode in CONTROL_CONDITIONS:
                    seed = int(
                        children[child_index].generate_state(
                            1,
                            dtype=np.uint64,
                        )[0]
                    )
                    rows.append(
                        {
                            "sample_size": sample_size,
                            "replicate": replicate,
                            "model": model.value,
                            "condition": condition,
                            "player_order": player_order.value,
                            "state_mode": state_mode.value,
                            "seed": seed,
                        }
                    )
                    child_index += 1
    return pd.DataFrame(rows)


def summarize_control_sweep(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = {
        "raw_mi_bits": "raw_mi",
        "corrected_mi_bits": "corrected_mi",
        "max_abs_sector_probability_deviation": "max_deviation",
        "runtime_seconds": "runtime_seconds",
    }
    group_columns = ["sample_size", "model", "condition"]
    for keys, group in results.groupby(group_columns, sort=True):
        sample_size, model, condition = keys
        row: dict[str, object] = {
            "sample_size": int(sample_size),
            "model": str(model),
            "condition": str(condition),
            "n_replicates": len(group),
            "player_order": str(group["player_order"].iloc[0]),
            "state_mode": str(group["state_mode"].iloc[0]),
        }
        for source, target in metrics.items():
            values = group[source].astype(float)
            row[f"{target}_mean"] = float(values.mean())
            row[f"{target}_sd"] = (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            )
            row[f"{target}_ci_lower"] = float(values.quantile(0.025))
            row[f"{target}_ci_upper"] = float(values.quantile(0.975))
        rows.append(row)
    return pd.DataFrame(rows)


def save_control_sweep_plot(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    largest_sizes = sorted(summary["sample_size"].unique())[-3:]

    for column_index, model in enumerate(CONTROL_MODELS):
        model_data = summary[summary["model"] == model.value]
        for row_index, zoom in enumerate((False, True)):
            ax = axes[row_index, column_index]
            plotted = (
                model_data[model_data["sample_size"].isin(largest_sizes)]
                if zoom
                else model_data
            )
            for condition, group in plotted.groupby("condition", sort=False):
                group = group.sort_values("sample_size")
                x = group["sample_size"].to_numpy(dtype=float)
                mean = group["corrected_mi_mean"].to_numpy(dtype=float)
                lower = group["corrected_mi_ci_lower"].to_numpy(dtype=float)
                upper = group["corrected_mi_ci_upper"].to_numpy(dtype=float)
                ax.plot(x, mean, marker="o", label=condition)
                ax.fill_between(x, lower, upper, alpha=0.13)
            ax.axhline(0.0, color="black", linewidth=0.8)
            ax.set_xscale("log")
            ax.set_xlabel("Spins per run")
            ax.set_ylabel("Bias-corrected MI (bits)")
            title_suffix = "high-N zoom" if zoom else "all sample sizes"
            ax.set_title(f"{model.value}: {title_suffix}")
            ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_dependency_control_sweep(
    wheel: Wheel,
    players: list[Player],
    base_config: SimulationConfig,
    sample_sizes: list[int],
    n_replicates: int,
    output_root: Path,
    progress_callback: ProgressCallback | None = None,
) -> pd.DataFrame:
    """Separate player-order effects from physical state inheritance."""

    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "master_seed": base_config.seed,
        "sample_sizes": sample_sizes,
        "n_replicates": n_replicates,
        "models": [model.value for model in CONTROL_MODELS],
        "conditions": [
            {
                "name": name,
                "player_order": player_order.value,
                "state_mode": state_mode.value,
            }
            for name, player_order, state_mode in CONTROL_CONDITIONS
        ],
        "reset_definition": (
            "Before each spin, start_turn is redrawn independently and "
            "uniformly from [0, 1) using a control RNG separate from the "
            "physical spinner RNG."
        ),
        "random_player_definition": (
            "Before each spin, a player is drawn independently and uniformly "
            "using a separate player-control RNG."
        ),
    }
    (output_root / "control_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    schedule = build_control_seed_schedule(
        base_config.seed,
        sample_sizes,
        n_replicates,
    )
    schedule.to_csv(output_root / "control_seed_manifest.csv", index=False)

    results_path = output_root / "control_results.csv"
    wrote_header = False
    rows = []
    total_runs = len(schedule)
    emit_progress(
        progress_callback,
        phase="controls",
        completed=0,
        total=total_runs,
        detail="starting dependency controls",
    )

    for completed, scheduled in enumerate(schedule.itertuples(index=False), 1):
        config = SimulationConfig(
            model=ModelLevel(scheduled.model),
            n_spins=int(scheduled.sample_size),
            initial_sector=base_config.initial_sector,
            seed=int(scheduled.seed),
            shared_omega_mean=base_config.shared_omega_mean,
            shared_omega_sd=base_config.shared_omega_sd,
            player_order=PlayerOrder(scheduled.player_order),
            state_mode=StateMode(scheduled.state_mode),
        )
        started_at = time.perf_counter()
        df = simulate(wheel, players, config)
        runtime_seconds = time.perf_counter() - started_at
        distribution = overall_distribution(df)
        mi = corrected_mutual_information_lag1(df["result"])
        row = {
            "sample_size": config.n_spins,
            "replicate": int(scheduled.replicate),
            "model": config.model.value,
            "condition": str(scheduled.condition),
            "player_order": config.player_order.value,
            "state_mode": config.state_mode.value,
            "seed": config.seed,
            "raw_mi_bits": mi["raw_bits"],
            "mi_bias_estimate_bits": mi["bias_estimate_bits"],
            "corrected_mi_bits": mi["corrected_bits"],
            "max_abs_sector_probability_deviation": float(
                distribution["deviation"].abs().max()
            ),
            "runtime_seconds": runtime_seconds,
        }
        rows.append(row)
        pd.DataFrame([row]).to_csv(
            results_path,
            mode="w" if not wrote_header else "a",
            header=not wrote_header,
            index=False,
        )
        wrote_header = True
        emit_progress(
            progress_callback,
            phase="controls",
            completed=completed,
            total=total_runs,
            model=config.model.value,
            detail=(
                f"{scheduled.condition} N={config.n_spins:,} "
                f"replicate={scheduled.replicate}/{n_replicates}"
            ),
        )

    results = pd.DataFrame(rows)
    results.to_csv(results_path, index=False)
    summary = summarize_control_sweep(results)
    summary.to_csv(output_root / "control_summary.csv", index=False)
    save_control_sweep_plot(summary, output_root / "control_mi.png")
    write_control_report(
        output_root,
        summary=summary,
        master_seed=base_config.seed,
        n_replicates=n_replicates,
    )
    return summary


# ============================================================
# Fractional-turn phase-kernel diagnostics
# ============================================================

PHASE_DIAGNOSTIC_CONDITIONS: tuple[
    tuple[ModelLevel, str, StateMode],
    ...,
] = (
    (ModelLevel.MODEL_1, "inherit", StateMode.INHERIT),
    (ModelLevel.MODEL_2, "inherit", StateMode.INHERIT),
    (ModelLevel.MODEL_2, "reset_continuous", StateMode.RESET_UNIFORM),
    (
        ModelLevel.MODEL_2,
        "reset_sector_centers",
        StateMode.RESET_SECTOR_UNIFORM,
    ),
    (ModelLevel.MODEL_3, "inherit", StateMode.INHERIT),
    (ModelLevel.MODEL_3, "reset_continuous", StateMode.RESET_UNIFORM),
    (
        ModelLevel.MODEL_3,
        "reset_sector_centers",
        StateMode.RESET_SECTOR_UNIFORM,
    ),
)


def build_phase_diagnostic_seed_schedule(
    master_seed: int,
    sample_sizes: list[int],
    n_replicates: int,
) -> pd.DataFrame:
    if not sample_sizes or any(size <= 1 for size in sample_sizes):
        raise ValueError("sample sizes must contain integers greater than 1")
    if n_replicates <= 0:
        raise ValueError("n_replicates must be > 0")

    total = len(sample_sizes) * n_replicates * len(
        PHASE_DIAGNOSTIC_CONDITIONS
    )
    children = np.random.SeedSequence(master_seed).spawn(total)
    rows = []
    child_index = 0
    for sample_size in sample_sizes:
        for replicate in range(1, n_replicates + 1):
            for model, condition, state_mode in PHASE_DIAGNOSTIC_CONDITIONS:
                seed = int(
                    children[child_index].generate_state(
                        1,
                        dtype=np.uint64,
                    )[0]
                )
                rows.append(
                    {
                        "sample_size": sample_size,
                        "replicate": replicate,
                        "model": model.value,
                        "condition": condition,
                        "state_mode": state_mode.value,
                        "seed": seed,
                    }
                )
                child_index += 1
    return pd.DataFrame(rows)


def summarize_phase_diagnostics(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in results.groupby(
        ["sample_size", "model", "condition"],
        sort=True,
    ):
        sample_size, model, condition = keys
        corrected = group["corrected_mi_bits"].astype(float)
        first_harmonic = group["phase_harmonic_1_amplitude"].astype(float)
        rows.append(
            {
                "sample_size": int(sample_size),
                "model": str(model),
                "condition": str(condition),
                "state_mode": str(group["state_mode"].iloc[0]),
                "n_replicates": len(group),
                "corrected_mi_mean": float(corrected.mean()),
                "corrected_mi_ci_lower": float(corrected.quantile(0.025)),
                "corrected_mi_ci_upper": float(corrected.quantile(0.975)),
                "phase_harmonic_1_amplitude_mean": float(
                    first_harmonic.mean()
                ),
                "phase_harmonic_1_amplitude_ci_lower": float(
                    first_harmonic.quantile(0.025)
                ),
                "phase_harmonic_1_amplitude_ci_upper": float(
                    first_harmonic.quantile(0.975)
                ),
            }
        )
    return pd.DataFrame(rows)


def save_phase_kernel_histogram_plot(
    histogram_rows: pd.DataFrame,
    output_path: Path,
) -> None:
    largest_size = int(histogram_rows["sample_size"].max())
    plotted = histogram_rows[
        (histogram_rows["sample_size"] == largest_size)
        & (histogram_rows["player"] == "all")
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, model in zip(axes, (
        ModelLevel.MODEL_1,
        ModelLevel.MODEL_2,
        ModelLevel.MODEL_3,
    )):
        group = plotted[plotted["model"] == model.value]
        averaged = group.groupby("phase_center_turn", sort=True)[
            "probability"
        ].mean()
        ax.plot(averaged.index, averaged.values, color="#175cd3")
        ax.axhline(
            float(group["expected_probability"].iloc[0]),
            color="black",
            linestyle="--",
            linewidth=0.8,
        )
        ax.set_title(model.value)
        ax.set_xlabel("Fractional stopping distance (turn)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Probability per bin")
    fig.suptitle(f"Increment phase kernel at N={largest_size:,}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_phase_harmonics_plot(
    harmonic_rows: pd.DataFrame,
    output_path: Path,
) -> None:
    largest_size = int(harmonic_rows["sample_size"].max())
    plotted = harmonic_rows[
        (harmonic_rows["sample_size"] == largest_size)
        & (harmonic_rows["player"] == "all")
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    for model, group in plotted.groupby("model", sort=True):
        averaged = group.groupby("harmonic", sort=True)["amplitude"].mean()
        ax.plot(averaged.index, averaged.values, marker="o", label=model)
    ax.set_xlabel("Circular harmonic")
    ax.set_ylabel("Amplitude")
    ax.set_xticks(range(1, 11))
    ax.grid(alpha=0.25)
    ax.legend()
    ax.set_title(f"Non-uniformity of fractional-turn increments at N={largest_size:,}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_phase_reset_plot(summary: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, model in zip(axes, CONTROL_MODELS):
        model_data = summary[summary["model"] == model.value]
        for condition, group in model_data.groupby("condition", sort=False):
            group = group.sort_values("sample_size")
            x = group["sample_size"].to_numpy(dtype=float)
            mean = group["corrected_mi_mean"].to_numpy(dtype=float)
            lower = group["corrected_mi_ci_lower"].to_numpy(dtype=float)
            upper = group["corrected_mi_ci_upper"].to_numpy(dtype=float)
            ax.plot(x, mean, marker="o", label=condition)
            ax.fill_between(x, lower, upper, alpha=0.13)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("Spins per run")
        ax.set_title(model.value)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Bias-corrected lag-1 MI (bits)")
    axes[1].legend()
    fig.suptitle("State inheritance and reset-definition robustness")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_phase_kernel_diagnostics(
    wheel: Wheel,
    players: list[Player],
    base_config: SimulationConfig,
    sample_sizes: list[int],
    n_replicates: int,
    output_root: Path,
    progress_callback: ProgressCallback | None = None,
    phase_bins: int = 40,
    max_harmonic: int = 10,
) -> pd.DataFrame:
    """Diagnose the increment kernel and test reset-definition robustness."""

    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "fractional-turn phase-kernel diagnostics",
        "master_seed": base_config.seed,
        "sample_sizes": sample_sizes,
        "n_replicates": n_replicates,
        "phase_bins": phase_bins,
        "max_harmonic": max_harmonic,
        "hypothesis": (
            "Non-uniform fractional stopping distance modulo one turn lets "
            "the inherited stop angle predict the next result."
        ),
        "prior_result": (
            "Randomizing player order did not remove the high-N MI plateau; "
            "continuous state reset did remove it."
        ),
        "predictions": [
            "Inherited Model 2/3 retain positive corrected lag-1 MI.",
            "Both continuous and sector-center resets approach zero MI.",
            "Increment-kernel harmonics expose departures from uniform phase.",
        ],
        "conditions": [
            {
                "model": model.value,
                "condition": condition,
                "state_mode": state_mode.value,
            }
            for model, condition, state_mode in PHASE_DIAGNOSTIC_CONDITIONS
        ],
        "angle_units": (
            "Simulation uses turns only. Complex circular conversion is "
            "confined to the analysis-only spinner_phase module."
        ),
        "parameters": "Illustrative, not fitted to a physical wheel.",
    }
    (output_root / "phase_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    schedule = build_phase_diagnostic_seed_schedule(
        base_config.seed,
        sample_sizes,
        n_replicates,
    )
    schedule.to_csv(output_root / "phase_seed_manifest.csv", index=False)

    results_rows: list[dict] = []
    histogram_rows: list[pd.DataFrame] = []
    harmonic_rows: list[pd.DataFrame] = []
    results_path = output_root / "phase_results.csv"
    wrote_header = False
    total_runs = len(schedule)
    emit_progress(
        progress_callback,
        phase="phase-kernel",
        completed=0,
        total=total_runs,
        detail="starting mechanism diagnostics",
    )

    for completed, scheduled in enumerate(schedule.itertuples(index=False), 1):
        config = SimulationConfig(
            model=ModelLevel(scheduled.model),
            n_spins=int(scheduled.sample_size),
            initial_sector=base_config.initial_sector,
            seed=int(scheduled.seed),
            shared_omega_mean=base_config.shared_omega_mean,
            shared_omega_sd=base_config.shared_omega_sd,
            player_order=PlayerOrder.FIXED_CYCLE,
            state_mode=StateMode(scheduled.state_mode),
        )
        started_at = time.perf_counter()
        df = simulate(wheel, players, config)
        runtime_seconds = time.perf_counter() - started_at
        mi = corrected_mutual_information_lag1(df["result"])
        all_harmonics = phase_harmonics(
            df["delta_turns"],
            max_harmonic=max_harmonic,
        )
        row = {
            "sample_size": config.n_spins,
            "replicate": int(scheduled.replicate),
            "model": config.model.value,
            "condition": str(scheduled.condition),
            "state_mode": config.state_mode.value,
            "seed": config.seed,
            "raw_mi_bits": mi["raw_bits"],
            "mi_bias_estimate_bits": mi["bias_estimate_bits"],
            "corrected_mi_bits": mi["corrected_bits"],
            "phase_harmonic_1_amplitude": float(
                all_harmonics.loc[
                    all_harmonics["harmonic"] == 1,
                    "amplitude",
                ].iloc[0]
            ),
            "runtime_seconds": runtime_seconds,
        }
        results_rows.append(row)
        pd.DataFrame([row]).to_csv(
            results_path,
            mode="w" if not wrote_header else "a",
            header=not wrote_header,
            index=False,
        )
        wrote_header = True

        if scheduled.condition == "inherit":
            for player_name, player_df in [
                ("all", df),
                *list(df.groupby("player", sort=True)),
            ]:
                histogram = phase_histogram(
                    player_df["delta_turns"],
                    n_bins=phase_bins,
                )
                histogram.insert(0, "player", player_name)
                histogram.insert(0, "model", config.model.value)
                histogram.insert(0, "replicate", int(scheduled.replicate))
                histogram.insert(0, "sample_size", config.n_spins)
                histogram_rows.append(histogram)

                harmonics = phase_harmonics(
                    player_df["delta_turns"],
                    max_harmonic=max_harmonic,
                )
                harmonics.insert(0, "player", player_name)
                harmonics.insert(0, "model", config.model.value)
                harmonics.insert(0, "replicate", int(scheduled.replicate))
                harmonics.insert(0, "sample_size", config.n_spins)
                harmonic_rows.append(harmonics)

        emit_progress(
            progress_callback,
            phase="phase-kernel",
            completed=completed,
            total=total_runs,
            model=config.model.value,
            detail=(
                f"{scheduled.condition} N={config.n_spins:,} "
                f"replicate={scheduled.replicate}/{n_replicates}"
            ),
        )

    results = pd.DataFrame(results_rows)
    results.to_csv(results_path, index=False)
    summary = summarize_phase_diagnostics(results)
    summary.to_csv(output_root / "phase_summary.csv", index=False)
    histograms = pd.concat(histogram_rows, ignore_index=True)
    harmonics = pd.concat(harmonic_rows, ignore_index=True)
    histograms.to_csv(output_root / "phase_histograms.csv", index=False)
    harmonics.to_csv(output_root / "phase_harmonics.csv", index=False)
    save_phase_kernel_histogram_plot(
        histograms,
        output_root / "phase_kernel.png",
    )
    save_phase_harmonics_plot(
        harmonics,
        output_root / "phase_harmonics.png",
    )
    save_phase_reset_plot(summary, output_root / "phase_reset_mi.png")
    write_phase_kernel_report(
        output_root,
        summary=summary,
        master_seed=base_config.seed,
        n_replicates=n_replicates,
    )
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


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def parse_seed(value: str) -> int | str:
    if value.lower() == "random":
        return "random"
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "seed must be a non-negative integer or 'random'"
        ) from error
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            "seed must be a non-negative integer or 'random'"
        )
    return parsed


def resolve_seed(seed: int | str) -> int:
    """Resolve random mode once, then record and reuse the concrete seed."""

    if seed == "random":
        return secrets.randbits(63)
    return int(seed)


def parse_sample_sizes(value: str) -> list[int]:
    try:
        sizes = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "sample sizes must be comma-separated integers"
        ) from error
    if not sizes or any(size <= 1 for size in sizes):
        raise argparse.ArgumentTypeError(
            "sample sizes must contain integers greater than 1"
        )
    return list(dict.fromkeys(sizes))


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
        type=parse_seed,
        default=42,
        help="Non-negative random seed, or 'random' to generate and record one.",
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
        "--sample-size-sweep",
        type=parse_sample_sizes,
        metavar="N1,N2,...",
        help="Repeat all models over comma-separated spin counts.",
    )

    parser.add_argument(
        "--control-sweep",
        type=parse_sample_sizes,
        metavar="N1,N2,...",
        help=(
            "Run Model 2/3 player-order and state-inheritance controls "
            "over comma-separated spin counts."
        ),
    )

    parser.add_argument(
        "--phase-kernel-diagnostics",
        type=parse_sample_sizes,
        metavar="N1,N2,...",
        help=(
            "Diagnose fractional stopping-distance kernels and compare "
            "continuous versus sector-center state resets."
        ),
    )

    parser.add_argument(
        "--replicates",
        type=positive_int,
        default=20,
        help="Independent paired replicates per sample size in sweep mode.",
    )

    parser.add_argument(
        "--mi-equivalence-threshold",
        type=positive_float,
        help="Practical equivalence bound for corrected MI in bits.",
    )

    parser.add_argument(
        "--deviation-equivalence-threshold",
        type=positive_float,
        help="Practical equivalence bound for maximum sector deviation.",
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

    args = parser.parse_args()
    selected_experiments = sum(
        option is not None and option is not False
        for option in (
            args.compare_all,
            args.sample_size_sweep,
            args.control_sweep,
            args.phase_kernel_diagnostics,
        )
    )
    if selected_experiments > 1:
        parser.error(
            "--compare-all, --sample-size-sweep, --control-sweep, and "
            "--phase-kernel-diagnostics are mutually exclusive"
        )
    return args


def main() -> None:
    args = parse_args()
    progress_callback = None if args.quiet else ConsoleProgress()
    resolved_seed = resolve_seed(args.seed)

    players = build_default_players()
    wheel = build_default_wheel()

    base_config = SimulationConfig(
        model=ModelLevel(args.model),
        n_spins=args.spins,
        initial_sector=args.initial_sector,
        seed=resolved_seed,
        shared_omega_mean=6.0,
        shared_omega_sd=0.6,
    )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Resolved seed: {resolved_seed}")

    if args.phase_kernel_diagnostics:
        summary = run_phase_kernel_diagnostics(
            wheel=wheel,
            players=players,
            base_config=base_config,
            sample_sizes=args.phase_kernel_diagnostics,
            n_replicates=args.replicates,
            output_root=args.output,
            progress_callback=progress_callback,
        )
        print("\n=== Fractional-turn phase-kernel diagnostics ===")
        display_columns = [
            "sample_size",
            "model",
            "condition",
            "n_replicates",
            "corrected_mi_mean",
            "corrected_mi_ci_lower",
            "corrected_mi_ci_upper",
            "phase_harmonic_1_amplitude_mean",
        ]
        print(summary[display_columns].to_string(index=False))
        report_path = args.output / "report.html"
        print(f"\nOutputs written to: {args.output.resolve()}")
        print(f"HTML report: {report_path.resolve()}")
        if args.open_report:
            open_report(report_path)
        return

    if args.control_sweep:
        summary = run_dependency_control_sweep(
            wheel=wheel,
            players=players,
            base_config=base_config,
            sample_sizes=args.control_sweep,
            n_replicates=args.replicates,
            output_root=args.output,
            progress_callback=progress_callback,
        )
        print("\n=== Dependency cause controls ===")
        display_columns = [
            "sample_size",
            "model",
            "condition",
            "n_replicates",
            "corrected_mi_mean",
            "corrected_mi_ci_lower",
            "corrected_mi_ci_upper",
        ]
        print(summary[display_columns].to_string(index=False))
        report_path = args.output / "report.html"
        print(f"\nOutputs written to: {args.output.resolve()}")
        print(f"HTML report: {report_path.resolve()}")
        if args.open_report:
            open_report(report_path)
        return

    if args.sample_size_sweep:
        summary = run_sample_size_sweep(
            wheel=wheel,
            players=players,
            base_config=base_config,
            sample_sizes=args.sample_size_sweep,
            n_replicates=args.replicates,
            output_root=args.output,
            progress_callback=progress_callback,
            mi_equivalence_threshold_bits=args.mi_equivalence_threshold,
            deviation_equivalence_threshold=(
                args.deviation_equivalence_threshold
            ),
        )
        print("\n=== Sample-size sweep ===")
        display_columns = [
            "sample_size",
            "model",
            "n_replicates",
            "raw_mi_mean",
            "corrected_mi_mean",
            "max_deviation_mean",
            "chi_square_rejection_rate",
        ]
        print(summary[display_columns].to_string(index=False))
        report_path = args.output / "report.html"
        print(f"\nOutputs written to: {args.output.resolve()}")
        print(f"HTML report: {report_path.resolve()}")
        if args.open_report:
            open_report(report_path)
        return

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
        seed=resolved_seed,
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

    mi = analysis["mutual_information"]
    print(f"raw:       {mi['raw_bits']:.8f} bits")
    print(f"bias:      {mi['bias_estimate_bits']:.8f} bits")
    print(f"corrected: {mi['corrected_bits']:.8f} bits")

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
