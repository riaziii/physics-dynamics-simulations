"""Experiment: Euler vs RK4 on the simple harmonic oscillator.

Runs the same undamped oscillator with both integrators at an identical
timestep and compares each against the exact analytical solution. Produces
a time-series overlay and a phase-space plot -- Euler visibly spirals
outward (gaining energy) while RK4 tracks the analytic loop.

Run from anywhere::

    python experiments/compare_euler_rk4_oscillator.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# Make the project root importable when run as a standalone script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plotting import plot_phase_space, show_if_interactive  # noqa: E402
from src.simulate import run_simulation  # noqa: E402
from src.systems import SimpleHarmonicOscillator  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def main() -> None:
    system = SimpleHarmonicOscillator(mass=1.0, k=1.0)
    state0 = np.array([1.0, 0.0])  # released from rest at x = 1
    dt = 0.1
    duration = 40.0

    t, hist_euler = run_simulation(system, state0, dt, duration, integrator="euler")
    _, hist_rk4 = run_simulation(system, state0, dt, duration, integrator="rk4")
    analytic = system.analytic(t, state0)  # shape (2, N)

    # Final-position error vs the analytic solution.
    err_euler = abs(hist_euler[-1, 0] - analytic[0, -1])
    err_rk4 = abs(hist_rk4[-1, 0] - analytic[0, -1])
    print(f"dt = {dt}, duration = {duration}")
    print(f"final |x| error  Euler: {err_euler:.6e}")
    print(f"final |x| error  RK4  : {err_rk4:.6e}")

    # Time-series overlay of position.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t, analytic[0], "k--", lw=1.5, label="analytic")
    ax.plot(t, hist_euler[:, 0], label="Euler", alpha=0.8)
    ax.plot(t, hist_rk4[:, 0], label="RK4", alpha=0.8)
    ax.set_title(f"SHO position: Euler vs RK4 vs analytic (dt = {dt})")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position x (m)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "compare_euler_rk4_timeseries.png"), dpi=130)
    print(f"saved {os.path.join(FIG_DIR, 'compare_euler_rk4_timeseries.png')}")

    # Phase-space portraits.
    plot_phase_space(
        hist_euler, title="Euler phase space (spirals outward)",
        save_path=os.path.join(FIG_DIR, "compare_euler_phase.png"),
    )
    plot_phase_space(
        hist_rk4, title="RK4 phase space (closed loop)",
        save_path=os.path.join(FIG_DIR, "compare_rk4_phase.png"),
    )

    show_if_interactive()


if __name__ == "__main__":
    main()
