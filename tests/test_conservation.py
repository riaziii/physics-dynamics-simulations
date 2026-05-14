"""Unit tests for conservation properties.

Focus: in systems with no damping or drive, total energy must stay
constant. RK4 should respect this far better than Euler, and a circular
orbit should keep a near-constant radius under RK4.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulate import energy_series, run_simulation  # noqa: E402
from src.systems import OrbitalSystem, SimpleHarmonicOscillator  # noqa: E402
from tests._runner import run_tests  # noqa: E402


def _max_relative_drift(system, hist) -> float:
    """Largest relative deviation of energy from its initial value."""
    energy = energy_series(system, hist)
    e0 = energy[0]
    return float(np.max(np.abs(energy - e0)) / abs(e0))


def test_orbital_radius_stable_with_rk4() -> None:
    """A circular orbit stays circular under RK4 for many periods."""
    system = OrbitalSystem(mu=1.0)
    radius = 1.0
    state0 = system.circular_state(radius)
    period = 2.0 * np.pi * np.sqrt(radius**3 / system.mu)

    _, hist = run_simulation(system, state0, dt=0.01, duration=10 * period, integrator="rk4")
    r = np.hypot(hist[:, 0], hist[:, 1])
    max_dev = float(np.max(np.abs(r - radius)))
    assert max_dev < 1e-3, f"RK4 circular orbit radius drifted by {max_dev:.3e}"


def test_orbital_radius_unstable_with_euler() -> None:
    """The same circular orbit visibly degrades under Euler -- a sanity check
    that the RK4 stability above is a real result, not a trivial setup."""
    system = OrbitalSystem(mu=1.0)
    radius = 1.0
    state0 = system.circular_state(radius)
    period = 2.0 * np.pi * np.sqrt(radius**3 / system.mu)

    _, hist = run_simulation(system, state0, dt=0.01, duration=10 * period, integrator="euler")
    r = np.hypot(hist[:, 0], hist[:, 1])
    max_dev = float(np.max(np.abs(r - radius)))
    assert max_dev > 1e-2, f"expected Euler orbit to drift, only saw {max_dev:.3e}"


def test_energy_drift_worse_for_euler_oscillator() -> None:
    """In the conservative SHO, Euler's energy drift exceeds RK4's."""
    system = SimpleHarmonicOscillator(mass=1.0, k=1.0)
    state0 = np.array([1.0, 0.0])
    dt, duration = 0.05, 50.0

    _, hist_euler = run_simulation(system, state0, dt, duration, integrator="euler")
    _, hist_rk4 = run_simulation(system, state0, dt, duration, integrator="rk4")

    drift_euler = _max_relative_drift(system, hist_euler)
    drift_rk4 = _max_relative_drift(system, hist_rk4)
    assert drift_rk4 < drift_euler, (
        f"RK4 drift ({drift_rk4:.3e}) should be below Euler ({drift_euler:.3e})"
    )
    # RK4 should keep the conservative system near machine-friendly accuracy.
    assert drift_rk4 < 1e-4, f"RK4 energy drift unexpectedly large: {drift_rk4:.3e}"


def test_energy_drift_worse_for_euler_orbit() -> None:
    """Same conclusion holds for the conservative circular orbit."""
    system = OrbitalSystem(mu=1.0)
    state0 = system.circular_state(1.0)
    dt, duration = 0.02, 60.0

    _, hist_euler = run_simulation(system, state0, dt, duration, integrator="euler")
    _, hist_rk4 = run_simulation(system, state0, dt, duration, integrator="rk4")

    drift_euler = _max_relative_drift(system, hist_euler)
    drift_rk4 = _max_relative_drift(system, hist_rk4)
    assert drift_rk4 < drift_euler, (
        f"RK4 drift ({drift_rk4:.3e}) should be below Euler ({drift_euler:.3e})"
    )


if __name__ == "__main__":
    raise SystemExit(run_tests(globals()))
