"""Experiment: orbital stability under Euler vs RK4.

Starts a body on an exact circular orbit and integrates many periods with
both integrators. A stable scheme keeps the orbital radius constant; Euler
spirals outward as it injects spurious energy, while RK4 stays tight.

Run from anywhere::

    python experiments/orbital_stability.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plotting import plot_orbit, show_if_interactive  # noqa: E402
from src.simulate import run_simulation  # noqa: E402
from src.systems import OrbitalSystem  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def main() -> None:
    system = OrbitalSystem(mu=1.0)
    radius = 1.0
    state0 = system.circular_state(radius)  # circular orbit in +y direction

    # One circular-orbit period is 2*pi*sqrt(r^3/mu); here that is 2*pi.
    period = 2.0 * np.pi * np.sqrt(radius**3 / system.mu)
    duration = 20.0 * period
    dt = 0.05

    t, hist_euler = run_simulation(system, state0, dt, duration, integrator="euler")
    _, hist_rk4 = run_simulation(system, state0, dt, duration, integrator="rk4")

    r_euler = np.hypot(hist_euler[:, 0], hist_euler[:, 1])
    r_rk4 = np.hypot(hist_rk4[:, 0], hist_rk4[:, 1])

    print(f"orbits simulated: {duration / period:.0f}, dt = {dt}")
    print(f"radius drift  Euler: {r_euler[0]:.4f} -> {r_euler[-1]:.4f} "
          f"(max dev {np.max(np.abs(r_euler - radius)):.4e})")
    print(f"radius drift  RK4  : {r_rk4[0]:.4f} -> {r_rk4[-1]:.4f} "
          f"(max dev {np.max(np.abs(r_rk4 - radius)):.4e})")

    # Trajectory plots.
    plot_orbit(
        hist_euler, title="Euler orbit (spirals outward)",
        save_path=os.path.join(FIG_DIR, "orbital_euler.png"),
    )
    plot_orbit(
        hist_rk4, title="RK4 orbit (stable)",
        save_path=os.path.join(FIG_DIR, "orbital_rk4.png"),
    )

    # Radius-vs-time comparison.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t, r_euler, label="Euler")
    ax.plot(t, r_rk4, label="RK4")
    ax.axhline(radius, color="k", ls="--", lw=1, label="ideal radius")
    ax.set_title("Orbital radius over time")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("orbital radius |r|")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "orbital_radius.png")
    fig.savefig(out, dpi=130)
    print(f"saved {out}")

    show_if_interactive()


if __name__ == "__main__":
    main()
