"""Unit tests for the physical systems.

Focus: the force/acceleration terms have the correct sign and magnitude,
since a sign error there is silent but corrupts every downstream result.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.systems import (  # noqa: E402
    DampedHarmonicOscillator,
    DrivenDampedOscillator,
    OrbitalSystem,
    SimpleHarmonicOscillator,
)
from tests._runner import run_tests  # noqa: E402


def test_sho_acceleration_is_restoring() -> None:
    """SHO acceleration always points back toward x = 0."""
    system = SimpleHarmonicOscillator(mass=1.0, k=4.0)
    # Positive displacement -> negative acceleration.
    _, a_pos = system.derivatives(0.0, np.array([2.0, 0.0]))
    assert a_pos < 0, f"expected restoring (negative) accel, got {a_pos}"
    # Negative displacement -> positive acceleration.
    _, a_neg = system.derivatives(0.0, np.array([-2.0, 0.0]))
    assert a_neg > 0, f"expected restoring (positive) accel, got {a_neg}"
    # Magnitude matches a = -(k/m) x exactly.
    assert np.isclose(a_pos, -(4.0 / 1.0) * 2.0)


def test_sho_derivative_first_component_is_velocity() -> None:
    """The first state derivative is the velocity itself."""
    system = SimpleHarmonicOscillator()
    dx, _ = system.derivatives(0.0, np.array([0.3, -1.7]))
    assert np.isclose(dx, -1.7)


def test_damped_oscillator_removes_energy() -> None:
    """A damper opposes motion: with x = 0, accel sign is opposite to v."""
    system = DampedHarmonicOscillator(mass=1.0, k=1.0, c=0.5)
    _, a = system.derivatives(0.0, np.array([0.0, 3.0]))
    assert a < 0, f"damping should oppose positive velocity, got {a}"
    _, a2 = system.derivatives(0.0, np.array([0.0, -3.0]))
    assert a2 > 0, f"damping should oppose negative velocity, got {a2}"


def test_driven_oscillator_drive_enters_at_t0() -> None:
    """At t = 0 the cosine drive contributes its full amplitude F0/m."""
    system = DrivenDampedOscillator(mass=2.0, k=1.0, c=0.0, F0=6.0, drive_omega=1.0)
    # At rest, at origin: only the drive term acts -> a = F0 / m = 3.0.
    _, a = system.derivatives(0.0, np.array([0.0, 0.0]))
    assert np.isclose(a, 3.0), f"expected drive accel 3.0, got {a}"


def test_orbital_acceleration_points_inward() -> None:
    """Gravity pulls the body toward the central mass at the origin."""
    system = OrbitalSystem(mu=1.0)
    state = np.array([2.0, 0.0, 0.0, 1.0])  # body on +x axis
    _, _, ax, ay = system.derivatives(0.0, state)
    assert ax < 0, f"gravity should pull toward origin (ax < 0), got {ax}"
    assert np.isclose(ay, 0.0), f"no transverse accel expected, got {ay}"
    # Magnitude obeys the inverse-square law: |a| = mu / r^2.
    assert np.isclose(abs(ax), 1.0 / 2.0**2)


def test_orbital_circular_velocity_formula() -> None:
    """circular_velocity returns sqrt(mu / r)."""
    system = OrbitalSystem(mu=4.0)
    assert np.isclose(system.circular_velocity(4.0), np.sqrt(4.0 / 4.0))
    assert np.isclose(system.circular_velocity(1.0), 2.0)


if __name__ == "__main__":
    raise SystemExit(run_tests(globals()))
