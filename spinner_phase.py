from __future__ import annotations

import numpy as np
import pandas as pd


def fractional_turns(delta_turns: pd.Series | np.ndarray) -> np.ndarray:
    """Return signed stopping distances reduced to the turn interval [0, 1)."""

    values = np.asarray(delta_turns, dtype=float)
    return np.mod(values, 1.0)


def phase_histogram(
    delta_turns: pd.Series | np.ndarray,
    *,
    n_bins: int = 40,
) -> pd.DataFrame:
    """Estimate the fractional-turn increment kernel on equally spaced bins."""

    if n_bins <= 1:
        raise ValueError("n_bins must be greater than 1")
    phases = fractional_turns(delta_turns)
    if phases.size == 0:
        raise ValueError("delta_turns must not be empty")
    counts, edges = np.histogram(phases, bins=n_bins, range=(0.0, 1.0))
    probability = counts / counts.sum()
    expected = 1.0 / n_bins
    return pd.DataFrame(
        {
            "bin": np.arange(1, n_bins + 1),
            "phase_start_turn": edges[:-1],
            "phase_end_turn": edges[1:],
            "phase_center_turn": (edges[:-1] + edges[1:]) / 2.0,
            "count": counts,
            "probability": probability,
            "expected_probability": expected,
            "deviation": probability - expected,
        }
    )


def phase_harmonics(
    delta_turns: pd.Series | np.ndarray,
    *,
    max_harmonic: int = 10,
) -> pd.DataFrame:
    """Measure circular Fourier amplitudes of the increment kernel.

    Conversion to a complex phase occurs only in this analysis module. The
    simulator itself continues to store and evolve angles exclusively in turns.
    A uniform fractional-turn kernel has population amplitude zero at every
    positive harmonic.
    """

    if max_harmonic <= 0:
        raise ValueError("max_harmonic must be greater than 0")
    phases = fractional_turns(delta_turns)
    if phases.size == 0:
        raise ValueError("delta_turns must not be empty")

    rows = []
    for harmonic in range(1, max_harmonic + 1):
        coefficient = np.mean(
            np.exp(2j * np.pi * harmonic * phases)
        )
        rows.append(
            {
                "harmonic": harmonic,
                "amplitude": float(abs(coefficient)),
                "power": float(abs(coefficient) ** 2),
            }
        )
    return pd.DataFrame(rows)
