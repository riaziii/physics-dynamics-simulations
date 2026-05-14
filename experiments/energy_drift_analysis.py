"""Experiment: accumulated energy drift in conservative systems.

For systems with no damping or drive, total energy must stay constant. This
script tracks the relative energy error over time for the simple harmonic
oscillator and the circular orbit, comparing Euler against RK4. Euler's
error grows roughly linearly with time; RK4's stays orders of magnitude
smaller.

Run from anywhere::

    python experiments/energy_drift_analysis.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plotting import plot_energy_drift, show_if_interactive  # noqa: E402
from src.simulate import energy_series, run_simulation  # noqa: E402
from src.systems import OrbitalSystem, SimpleHarmonicOscillator  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def _relative_drift(energy: np.ndarray) -> float:
    """Largest relative deviation of an energy series from its initial value."""
    e0 = energy[0]
    return float(np.max(np.abs(energy - e0)) / abs(e0))


def analyse_oscillator() -> None:
    system = SimpleHarmonicOscillator(mass=1.0, k=1.0)
    state0 = np.array([1.0, 0.0])
    dt, duration = 0.05, 60.0

    t, hist_euler = run_simulation(system, state0, dt, duration, integrator="euler")
    _, hist_rk4 = run_simulation(system, state0, dt, duration, integrator="rk4")
    e_euler = energy_series(system, hist_euler)
    e_rk4 = energy_series(system, hist_rk4)

    print("Simple harmonic oscillator (conservative):")
    print(f"  max relative energy drift  Euler: {_relative_drift(e_euler):.3e}")
    print(f"  max relative energy drift  RK4  : {_relative_drift(e_rk4):.3e}")

    plot_energy_drift(
        t, np.column_stack([e_euler, e_rk4]),
        labels=["Euler", "RK4"],
        title="SHO energy drift (relative)",
        save_path=os.path.join(FIG_DIR, "energy_drift_oscillator.png"),
    )


def analyse_orbit() -> None:
    system = OrbitalSystem(mu=1.0)
    state0 = system.circular_state(1.0)
    dt, duration = 0.02, 80.0

    t, hist_euler = run_simulation(system, state0, dt, duration, integrator="euler")
    _, hist_rk4 = run_simulation(system, state0, dt, duration, integrator="rk4")
    e_euler = energy_series(system, hist_euler)
    e_rk4 = energy_series(system, hist_rk4)

    print("Circular orbit (conservative):")
    print(f"  max relative energy drift  Euler: {_relative_drift(e_euler):.3e}")
    print(f"  max relative energy drift  RK4  : {_relative_drift(e_rk4):.3e}")

    plot_energy_drift(
        t, np.column_stack([e_euler, e_rk4]),
        labels=["Euler", "RK4"],
        title="Orbital energy drift (relative)",
        save_path=os.path.join(FIG_DIR, "energy_drift_orbital.png"),
    )


def main() -> None:
    analyse_oscillator()
    analyse_orbit()
    show_if_interactive()


if __name__ == "__main__":
    main()
