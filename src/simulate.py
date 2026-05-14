"""Generic simulation runner.

``run_simulation`` steps an arbitrary state-vector system forward in time
using a chosen integrator. It is deliberately ignorant of the physics (it
only calls ``system.derivatives``) and of the plotting layer (it just
returns arrays).
"""
from __future__ import annotations

from typing import Callable, Union

import numpy as np

from .integrators import INTEGRATORS

Integrator = Union[str, Callable]


def run_simulation(
    system,
    state0,
    dt: float,
    duration: float,
    integrator: Integrator = "rk4",
):
    """Integrate ``system`` from ``state0`` for ``duration`` seconds.

    Parameters
    ----------
    system : object
        Anything exposing ``derivatives(t, state) -> np.ndarray``.
    state0 : array-like
        Initial state vector.
    dt : float
        Timestep (s). Must be positive.
    duration : float
        Total simulated time (s).
    integrator : str or callable
        ``"euler"``, ``"rk4"``, or a callable with the signature
        ``step(deriv_fn, t, state, dt) -> new_state``.

    Returns
    -------
    t : np.ndarray, shape (N,)
        Sample times, starting at 0.
    history : np.ndarray, shape (N, len(state0))
        State vector at each sample time; ``history[0]`` is ``state0``.

    Notes
    -----
    The number of steps is ``round(duration / dt)``, so the final time may
    differ from ``duration`` by up to half a timestep.
    """
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")

    if callable(integrator):
        step = integrator
    elif integrator in INTEGRATORS:
        step = INTEGRATORS[integrator]
    else:
        raise KeyError(
            f"unknown integrator {integrator!r}; "
            f"choose from {sorted(INTEGRATORS)} or pass a callable"
        )

    state = np.asarray(state0, dtype=float)
    n_steps = int(round(duration / dt))
    t = np.linspace(0.0, n_steps * dt, n_steps + 1)

    history = np.empty((n_steps + 1, state.size))
    history[0] = state

    deriv = system.derivatives
    for i in range(n_steps):
        state = step(deriv, t[i], state, dt)
        history[i + 1] = state

    return t, history


def energy_series(system, history: np.ndarray) -> np.ndarray:
    """Total energy at every stored state.

    Parameters
    ----------
    system : object
        Anything exposing ``energy(state) -> float``.
    history : np.ndarray, shape (N, D)
        State history as returned by :func:`run_simulation`.

    Returns
    -------
    np.ndarray, shape (N,)
        Energy at each sample time.
    """
    return np.array([system.energy(s) for s in history])
