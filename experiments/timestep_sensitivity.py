"""Experiment: timestep sensitivity and order of convergence.

Sweeps a range of timesteps for the simple harmonic oscillator and measures
the final-state error against the analytical solution for both integrators.
On a log-log plot the error slopes reveal the convergence order: ~1 for
Euler, ~4 for RK4.

Run from anywhere::

    python experiments/timestep_sensitivity.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plotting import show_if_interactive  # noqa: E402
from src.simulate import run_simulation  # noqa: E402
from src.systems import SimpleHarmonicOscillator  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def final_state_error(system, state0, dt, duration, integrator) -> float:
    """Euclidean error of the final state vs the analytic solution."""
    t, hist = run_simulation(system, state0, dt, duration, integrator=integrator)
    analytic = system.analytic(t, state0)
    return float(np.linalg.norm(hist[-1] - analytic[:, -1]))


def main() -> None:
    system = SimpleHarmonicOscillator(mass=1.0, k=1.0)
    state0 = np.array([1.0, 0.0])
    duration = 20.0
    timesteps = np.array([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125])

    err_euler = np.array(
        [final_state_error(system, state0, dt, duration, "euler") for dt in timesteps]
    )
    err_rk4 = np.array(
        [final_state_error(system, state0, dt, duration, "rk4") for dt in timesteps]
    )

    # Estimate convergence order from a log-log fit (slope).
    order_euler = np.polyfit(np.log(timesteps), np.log(err_euler), 1)[0]
    order_rk4 = np.polyfit(np.log(timesteps), np.log(err_rk4), 1)[0]
    print("dt        Euler error      RK4 error")
    for dt, ee, er in zip(timesteps, err_euler, err_rk4):
        print(f"{dt:<8} {ee:<16.3e} {er:.3e}")
    print(f"estimated convergence order  Euler ~ {order_euler:.2f} (expect ~1)")
    print(f"estimated convergence order  RK4   ~ {order_rk4:.2f} (expect ~4)")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(timesteps, err_euler, "o-", label=f"Euler (slope {order_euler:.2f})")
    ax.loglog(timesteps, err_rk4, "s-", label=f"RK4 (slope {order_rk4:.2f})")
    ax.set_title("Timestep sensitivity: final-state error vs dt")
    ax.set_xlabel("timestep dt (s)")
    ax.set_ylabel("final-state error (L2)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "timestep_sensitivity.png")
    fig.savefig(out, dpi=130)
    print(f"saved {out}")

    show_if_interactive()


if __name__ == "__main__":
    main()
