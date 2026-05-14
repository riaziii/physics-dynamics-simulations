"""Animation: a body orbiting a central mass under inverse-square gravity.

The initial speed is below the circular-orbit speed for this radius, so the
orbit is an ellipse: the body speeds up near the central mass (periapsis) and
slows down far from it (apoapsis), tracing out Kepler's laws. Run with RK4 so
the ellipse closes on itself instead of drifting.

Run from anywhere::

    python animations/animate_orbit.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.animation import animate_orbit, show_if_interactive  # noqa: E402
from src.simulate import run_simulation  # noqa: E402
from src.systems import OrbitalSystem  # noqa: E402

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "animations"
)


def main() -> None:
    system = OrbitalSystem(mu=1.0)
    # Circular speed at r = 1 is sqrt(mu/r) = 1.0; 0.8 gives a bound ellipse.
    state0 = np.array([1.0, 0.0, 0.0, 0.8])
    t, history = run_simulation(system, state0, dt=0.01, duration=30.0, integrator="rk4")

    anim, _fig = animate_orbit(
        t, history,
        title="Elliptical orbit under inverse-square gravity (RK4)",
        stride=4,
        save_path=os.path.join(OUT_DIR, "orbit.mp4"),
    )
    show_if_interactive()


if __name__ == "__main__":
    main()
