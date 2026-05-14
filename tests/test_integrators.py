"""Unit tests for the numerical integrators.

Focus: RK4 is meaningfully more accurate than Euler at the same timestep,
and both reduce error as the timestep shrinks.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulate import run_simulation  # noqa: E402
from src.systems import SimpleHarmonicOscillator  # noqa: E402
from tests._runner import run_tests  # noqa: E402


def _final_error(integrator: str, dt: float, duration: float = 10.0) -> float:
    """L2 error of the final state vs the SHO analytic solution."""
    system = SimpleHarmonicOscillator(mass=1.0, k=1.0)
    state0 = np.array([1.0, 0.0])
    t, hist = run_simulation(system, state0, dt, duration, integrator=integrator)
    analytic = system.analytic(t, state0)
    return float(np.linalg.norm(hist[-1] - analytic[:, -1]))


def test_rk4_more_accurate_than_euler_small_dt() -> None:
    """At a small timestep, RK4's final-state error is far below Euler's."""
    dt = 0.01
    err_euler = _final_error("euler", dt)
    err_rk4 = _final_error("rk4", dt)
    assert err_rk4 < err_euler, (
        f"RK4 ({err_rk4:.3e}) should beat Euler ({err_euler:.3e})"
    )
    # RK4 should be better by a wide margin, not just marginally.
    assert err_rk4 < err_euler / 100.0, (
        f"expected RK4 >=100x better; euler={err_euler:.3e} rk4={err_rk4:.3e}"
    )


def test_euler_error_shrinks_with_timestep() -> None:
    """Halving dt should reduce Euler's error (first-order convergence)."""
    coarse = _final_error("euler", 0.1)
    fine = _final_error("euler", 0.05)
    assert fine < coarse, f"smaller dt should help: {fine:.3e} !< {coarse:.3e}"


def test_rk4_convergence_order_is_high() -> None:
    """RK4's error drops steeply as dt shrinks (order ~4)."""
    coarse = _final_error("rk4", 0.1)
    fine = _final_error("rk4", 0.05)
    # A 4th-order method improves by roughly 2**4 = 16x when dt is halved.
    assert fine < coarse / 8.0, (
        f"expected steep RK4 convergence: coarse={coarse:.3e} fine={fine:.3e}"
    )


def test_integrators_preserve_state_shape() -> None:
    """The runner returns a history whose width matches the state vector."""
    system = SimpleHarmonicOscillator()
    t, hist = run_simulation(system, [1.0, 0.0], dt=0.1, duration=5.0, integrator="rk4")
    assert hist.shape[0] == t.shape[0]
    assert hist.shape[1] == 2


if __name__ == "__main__":
    raise SystemExit(run_tests(globals()))
