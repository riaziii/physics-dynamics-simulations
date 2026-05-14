"""Animation: sinusoidally driven damped oscillator.

The mass starts at rest. Early on the motion is a messy transient -- the
natural response and the drive interfering. As the transient damps out, the
mass settles into a clean steady-state oscillation at the drive frequency.
Here the drive is tuned to the natural frequency (resonance), so the
steady-state amplitude is large.

Run from anywhere::

    python animations/animate_driven_oscillator.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.animation import animate_spring_oscillator, show_if_interactive  # noqa: E402
from src.simulate import run_simulation  # noqa: E402
from src.systems import DrivenDampedOscillator  # noqa: E402

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "animations"
)


def main() -> None:
    # Natural frequency is sqrt(k/m) = 1.0; drive at the same frequency = resonance.
    system = DrivenDampedOscillator(
        mass=1.0, k=1.0, c=0.3, F0=1.0, drive_omega=1.0
    )
    state0 = np.array([0.0, 0.0])  # start at rest at equilibrium
    t, history = run_simulation(system, state0, dt=0.02, duration=70.0, integrator="rk4")

    anim, _fig = animate_spring_oscillator(
        t, history,
        title="Driven damped oscillator (RK4) -- transient then steady state",
        stride=3,
        save_path=os.path.join(OUT_DIR, "driven_oscillator.mp4"),
    )
    show_if_interactive()


if __name__ == "__main__":
    main()
