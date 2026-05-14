"""Visualization helpers.

Every function here consumes plain NumPy arrays -- it knows nothing about
systems or integrators. Each helper builds a Matplotlib figure, optionally
saves it to ``save_path``, and returns ``(fig, ax)`` so callers can tweak or
display it further.
"""
from __future__ import annotations

from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def plot_time_series(
    t: np.ndarray,
    history: np.ndarray,
    labels: Sequence[str] | None = None,
    title: str = "Time series",
    xlabel: str = "time (s)",
    ylabel: str = "state",
    save_path: str | None = None,
):
    """Plot every component of a state history against time.

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Sample times.
    history : np.ndarray, shape (N, D)
        State history.
    labels : sequence of str, optional
        One label per state component. Defaults to ``state[0]``, ``state[1]``...
    """
    history = np.asarray(history)
    n_components = history.shape[1]
    if labels is None:
        labels = [f"state[{i}]" for i in range(n_components)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in range(n_components):
        ax.plot(t, history[:, i], label=labels[i])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig, ax


def plot_phase_space(
    history: np.ndarray,
    x_index: int = 0,
    v_index: int = 1,
    title: str = "Phase space",
    xlabel: str = "position",
    ylabel: str = "velocity",
    save_path: str | None = None,
):
    """Plot one state component against another (position vs velocity by default).

    A closed loop indicates a conserved orbit in phase space; a spiral
    indicates energy gain (outward) or loss (inward).
    """
    history = np.asarray(history)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot(history[:, x_index], history[:, v_index], lw=1.0)
    ax.scatter(
        [history[0, x_index]], [history[0, v_index]],
        color="green", zorder=3, label="start",
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig, ax


def plot_orbit(
    history: np.ndarray,
    x_index: int = 0,
    y_index: int = 1,
    title: str = "Orbital trajectory",
    save_path: str | None = None,
):
    """Plot a 2D orbital trajectory with the central body at the origin."""
    history = np.asarray(history)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(history[:, x_index], history[:, y_index], lw=1.0, label="trajectory")
    ax.scatter([0.0], [0.0], color="orange", s=120, zorder=3, label="central body")
    ax.scatter(
        [history[0, x_index]], [history[0, y_index]],
        color="green", zorder=3, label="start",
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig, ax


def plot_energy_drift(
    t: np.ndarray,
    energy: np.ndarray,
    labels: Sequence[str] | None = None,
    title: str = "Energy drift",
    relative: bool = True,
    save_path: str | None = None,
):
    """Plot energy (or relative energy error) versus time.

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Sample times.
    energy : np.ndarray
        Either a single energy series, shape ``(N,)``, or several stacked
        as columns, shape ``(N, K)``.
    labels : sequence of str, optional
        One label per energy series.
    relative : bool
        If True, plot ``(E - E0) / |E0|`` (dimensionless drift). If False,
        plot raw energy.
    """
    energy = np.asarray(energy, dtype=float)
    if energy.ndim == 1:
        energy = energy[:, None]
    n_series = energy.shape[1]
    if labels is None:
        labels = [f"series {i}" for i in range(n_series)]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in range(n_series):
        series = energy[:, i]
        if relative:
            e0 = series[0]
            y = (series - e0) / abs(e0) if e0 != 0 else series - e0
        else:
            y = series
        ax.plot(t, y, label=labels[i])

    ax.set_title(title)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("relative energy error (E - E0) / |E0|" if relative else "energy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig, ax


def show_if_interactive() -> None:
    """Call ``plt.show()`` only when an interactive (GUI) backend is active.

    Lets the experiment scripts pop up windows in a normal session while
    staying silent under headless / Agg backends (e.g. CI).
    """
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()


def _maybe_save(fig, save_path: str | None) -> None:
    """Save ``fig`` to ``save_path`` if one was given."""
    if save_path:
        fig.savefig(save_path, dpi=130)
        print(f"saved {save_path}")
