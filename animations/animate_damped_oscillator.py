"""Animation: damped mass on a horizontal spring.

The damper removes energy every cycle, so the oscillation amplitude visibly
decays and the mass settles toward the equilibrium line. This is the
qualitative behaviour static end-state plots cannot convey on their own.

Run from anywhere::

    python animations/animate_damped_oscillator.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.animation import animate_spring_oscillator, show_if_interactive  # noqa: E402
from src.simulate import run_simulation  # noqa: E402
from src.systems import DampedHarmonicOscillator  # noqa: E402

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "animations"
)


def main() -> None:
    system = DampedHarmonicOscillator(mass=1.0, k=1.0, c=0.3)
    state0 = np.array([2.0, 0.0])  # released from rest at x = 2 m
    t, history = run_simulation(system, state0, dt=0.02, duration=40.0, integrator="rk4")

    anim, _fig = animate_spring_oscillator(
        t, history,
        title="Damped harmonic oscillator (RK4) -- amplitude decays to rest",
        stride=3,
        save_path=os.path.join(OUT_DIR, "damped_oscillator.mp4"),
    )
    show_if_interactive()


if __name__ == "__main__":
    main()
