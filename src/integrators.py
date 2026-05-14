"""Numerical integrators for state-vector ODE systems.

Every integrator advances a state vector by one timestep through an
identical interface, which makes them fully interchangeable::

    new_state = integrator(deriv_fn, t, state, dt)

where ``deriv_fn(t, state) -> dstate/dt`` returns the time derivative of the
state vector as a NumPy array. Integrators contain no physics -- they only
ever see the derivative function supplied by a system.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

# A derivative function maps (time, state) -> d(state)/dt.
DerivFn = Callable[[float, np.ndarray], np.ndarray]


def euler_step(deriv_fn: DerivFn, t: float, state: np.ndarray, dt: float) -> np.ndarray:
    """Advance the state by one step with the explicit (forward) Euler method.

    Parameters
    ----------
    deriv_fn : callable
        ``deriv_fn(t, state)`` returning d(state)/dt.
    t : float
        Current time.
    state : np.ndarray
        Current state vector.
    dt : float
        Timestep.

    Returns
    -------
    np.ndarray
        State vector advanced by ``dt``.

    Notes
    -----
    First-order accurate: local truncation error is O(dt^2), global error
    O(dt). Costs a single derivative evaluation per step, but accumulates
    error quickly and *adds* energy in oscillatory and orbital systems.
    """
    return state + dt * deriv_fn(t, state)


def rk4_step(deriv_fn: DerivFn, t: float, state: np.ndarray, dt: float) -> np.ndarray:
    """Advance the state by one step with the classic 4th-order Runge-Kutta method.

    Parameters
    ----------
    deriv_fn : callable
        ``deriv_fn(t, state)`` returning d(state)/dt.
    t : float
        Current time.
    state : np.ndarray
        Current state vector.
    dt : float
        Timestep.

    Returns
    -------
    np.ndarray
        State vector advanced by ``dt``.

    Notes
    -----
    Fourth-order accurate: global error O(dt^4). Uses four derivative
    evaluations per step (k1..k4), giving dramatically better trajectory
    stability and energy behaviour than Euler at the same timestep.
    """
    k1 = deriv_fn(t, state)
    k2 = deriv_fn(t + 0.5 * dt, state + 0.5 * dt * k1)
    k3 = deriv_fn(t + 0.5 * dt, state + 0.5 * dt * k2)
    k4 = deriv_fn(t + dt, state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# Registry so callers can select an integrator by name.
INTEGRATORS: dict[str, DerivFn] = {
    "euler": euler_step,
    "rk4": rk4_step,
}
