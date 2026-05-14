"""Animation: undamped mass on a horizontal spring.

Shows a simple harmonic oscillator -- the mass swings back and forth forever
with constant amplitude, the signature of an energy-conserving system. Run
with RK4 so the amplitude stays visually constant.

Run from anywhere::

    python animations/animate_simple_oscillator.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.animation import animate_spring_oscillator, show_if_interactive  # noqa: E402
from src.simulate import run_simulation  # noqa: E402
from src.systems import SimpleHarmonicOscillator  # noqa: E402

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "animations"
)


def main() -> None:
    system = SimpleHarmonicOscillator(mass=1.0, k=1.0)
    state0 = np.array([2.0, 0.0])  # released from rest at x = 2 m
    t, history = run_simulation(system, state0, dt=0.02, duration=25.0, integrator="rk4")

    anim, _fig = animate_spring_oscillator(
        t, history,
        title="Simple harmonic oscillator (RK4) -- constant amplitude",
        stride=3,
        save_path=os.path.join(OUT_DIR, "simple_oscillator.mp4"),
    )
    show_if_interactive()


if __name__ == "__main__":
    main()
