"""Animation: Euler vs RK4 on the same circular orbit, side by side.

Both panels start from an identical exact circular-orbit initial condition
and use the same timestep. The Euler panel spirals outward as the method
injects spurious energy every step; the RK4 panel holds a tight circle.
Sharing axis limits across both panels makes the drift unmistakable.

Run from anywhere::

    python animations/animate_euler_vs_rk4.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.animation import animate_euler_vs_rk4, show_if_interactive  # noqa: E402
from src.simulate import run_simulation  # noqa: E402
from src.systems import OrbitalSystem  # noqa: E402

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "animations"
)


def main() -> None:
    system = OrbitalSystem(mu=1.0)
    radius = 1.0
    state0 = system.circular_state(radius)  # exact circular orbit

    # A moderately large timestep so Euler's drift is visible within a few orbits.
    period = 2.0 * np.pi * np.sqrt(radius**3 / system.mu)
    dt = 0.05
    duration = 8.0 * period

    t, hist_euler = run_simulation(system, state0, dt, duration, integrator="euler")
    _, hist_rk4 = run_simulation(system, state0, dt, duration, integrator="rk4")

    anim, _fig = animate_euler_vs_rk4(
        t, hist_euler, hist_rk4,
        kind="orbit",
        title="Euler vs RK4 -- circular orbit, identical dt (Euler spirals out)",
        stride=2,
        save_path=os.path.join(OUT_DIR, "euler_vs_rk4_orbit.mp4"),
    )
    show_if_interactive()


if __name__ == "__main__":
    main()
