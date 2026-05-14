"""Physical systems expressed in a common state-vector form.

Every system implements the same small contract:

    derivatives(t, state) -> np.ndarray   # d(state)/dt
    energy(state)         -> float        # total mechanical energy

Some systems additionally expose ``analytic(t, state0)`` (closed-form
solution) or helper constructors used by the experiments and tests.

State-vector layouts
--------------------
1D oscillators  : [x, v]
2D orbit        : [x, y, vx, vy]
Double pendulum : [theta1, theta2, omega1, omega2]

Keeping force/derivative logic here -- separate from integration and
plotting -- is the "state-vector architecture" the project is built
around: systems know physics, integrators know numerics, plotting knows
visualization.

Units are SI throughout (m, kg, s, rad) unless a system is constructed
with explicitly non-dimensional parameters.
"""
from __future__ import annotations

import numpy as np


class SimpleHarmonicOscillator:
    """Undamped mass-spring oscillator: ``m x'' + k x = 0``.

    Parameters
    ----------
    mass : float
        Mass ``m`` (kg).
    k : float
        Spring constant ``k`` (N/m).

    Notes
    -----
    Angular frequency ``omega = sqrt(k / m)``. The total energy
    ``E = 1/2 m v^2 + 1/2 k x^2`` is conserved exactly, which makes this
    the primary benchmark for energy-drift analysis.
    """

    def __init__(self, mass: float = 1.0, k: float = 1.0) -> None:
        self.mass = float(mass)
        self.k = float(k)
        self.omega = np.sqrt(self.k / self.mass)

    def derivatives(self, t: float, state: np.ndarray) -> np.ndarray:
        """Return ``[v, a]`` with acceleration ``a = -(k/m) x``."""
        x, v = state
        return np.array([v, -self.k / self.mass * x])

    def energy(self, state: np.ndarray) -> float:
        """Total mechanical energy ``1/2 m v^2 + 1/2 k x^2`` (J)."""
        x, v = state
        return 0.5 * self.mass * v**2 + 0.5 * self.k * x**2

    def analytic(self, t: np.ndarray, state0: np.ndarray) -> np.ndarray:
        """Closed-form solution ``[x(t), v(t)]`` for initial state ``state0``.

        ``x(t) = x0 cos(w t) + (v0 / w) sin(w t)`` with ``w = omega``.
        """
        x0, v0 = state0
        w = self.omega
        x = x0 * np.cos(w * t) + (v0 / w) * np.sin(w * t)
        v = -x0 * w * np.sin(w * t) + v0 * np.cos(w * t)
        return np.stack([x, v])


class DampedHarmonicOscillator:
    """Mass-spring-damper: ``m x'' + c x' + k x = 0``.

    Parameters
    ----------
    mass : float
        Mass ``m`` (kg).
    k : float
        Spring constant ``k`` (N/m).
    c : float
        Linear damping coefficient ``c`` (N.s/m).

    Notes
    -----
    Mechanical energy decays monotonically because the damper removes
    energy from the system; it is *not* a conserved quantity here.
    """

    def __init__(self, mass: float = 1.0, k: float = 1.0, c: float = 0.2) -> None:
        self.mass = float(mass)
        self.k = float(k)
        self.c = float(c)
        self.omega = np.sqrt(self.k / self.mass)

    def derivatives(self, t: float, state: np.ndarray) -> np.ndarray:
        """Return ``[v, a]`` with ``a = -(k x + c v) / m``."""
        x, v = state
        a = -(self.k * x + self.c * v) / self.mass
        return np.array([v, a])

    def energy(self, state: np.ndarray) -> float:
        """Instantaneous mechanical energy ``1/2 m v^2 + 1/2 k x^2`` (J)."""
        x, v = state
        return 0.5 * self.mass * v**2 + 0.5 * self.k * x**2


class DrivenDampedOscillator:
    """Sinusoidally driven mass-spring-damper.

    ``m x'' + c x' + k x = F0 cos(omega_d t)``

    Parameters
    ----------
    mass : float
        Mass ``m`` (kg).
    k : float
        Spring constant ``k`` (N/m).
    c : float
        Linear damping coefficient ``c`` (N.s/m).
    F0 : float
        Drive force amplitude (N).
    drive_omega : float
        Drive angular frequency ``omega_d`` (rad/s).

    Notes
    -----
    After transients decay the system settles into a steady-state
    oscillation at ``drive_omega``; energy is exchanged with the drive,
    so mechanical energy is not conserved.
    """

    def __init__(
        self,
        mass: float = 1.0,
        k: float = 1.0,
        c: float = 0.2,
        F0: float = 1.0,
        drive_omega: float = 1.0,
    ) -> None:
        self.mass = float(mass)
        self.k = float(k)
        self.c = float(c)
        self.F0 = float(F0)
        self.drive_omega = float(drive_omega)
        self.omega = np.sqrt(self.k / self.mass)

    def derivatives(self, t: float, state: np.ndarray) -> np.ndarray:
        """Return ``[v, a]`` including the time-dependent drive term."""
        x, v = state
        drive = self.F0 * np.cos(self.drive_omega * t)
        a = (-(self.k * x + self.c * v) + drive) / self.mass
        return np.array([v, a])

    def energy(self, state: np.ndarray) -> float:
        """Instantaneous mechanical energy ``1/2 m v^2 + 1/2 k x^2`` (J)."""
        x, v = state
        return 0.5 * self.mass * v**2 + 0.5 * self.k * x**2


class OrbitalSystem:
    """2D point mass orbiting a fixed central body under inverse-square gravity.

    ``a = -mu * r_vec / |r_vec|^3``  with  ``mu = G * M_central``.

    Parameters
    ----------
    mu : float
        Standard gravitational parameter ``G * M`` (m^3 / s^2). The
        default ``mu = 1`` gives a convenient non-dimensional system.

    Notes
    -----
    State is ``[x, y, vx, vy]``. The specific orbital energy (energy per
    unit mass) ``eps = 1/2 |v|^2 - mu / |r|`` is conserved, and the orbit
    is bound when ``eps < 0``.
    """

    def __init__(self, mu: float = 1.0) -> None:
        self.mu = float(mu)

    def derivatives(self, t: float, state: np.ndarray) -> np.ndarray:
        """Return ``[vx, vy, ax, ay]`` from inverse-square gravity."""
        x, y, vx, vy = state
        r = np.hypot(x, y)
        r3 = r**3
        ax = -self.mu * x / r3
        ay = -self.mu * y / r3
        return np.array([vx, vy, ax, ay])

    def energy(self, state: np.ndarray) -> float:
        """Specific orbital energy ``1/2 |v|^2 - mu / |r|`` (J/kg)."""
        x, y, vx, vy = state
        r = np.hypot(x, y)
        return 0.5 * (vx**2 + vy**2) - self.mu / r

    def circular_velocity(self, radius: float) -> float:
        """Speed for a circular orbit of the given radius: ``sqrt(mu / r)``."""
        return np.sqrt(self.mu / radius)

    def circular_state(self, radius: float) -> np.ndarray:
        """Initial state for a circular orbit of ``radius`` in the +y direction."""
        return np.array([radius, 0.0, 0.0, self.circular_velocity(radius)])


class DoublePendulum:
    """Double pendulum scaffold -- two point masses on massless rigid rods.

    Parameters
    ----------
    m1, m2 : float
        Bob masses (kg).
    l1, l2 : float
        Rod lengths (m).
    g : float
        Gravitational acceleration (m/s^2).

    Notes
    -----
    State is ``[theta1, theta2, omega1, omega2]`` where angles are measured
    from the downward vertical. The system is chaotic, so it is included as
    a working scaffold for visual demos and future extensions rather than as
    a validation benchmark. Total energy is conserved in the continuous
    system, which still makes it a useful stress test for integrators.
    """

    def __init__(
        self,
        m1: float = 1.0,
        m2: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        g: float = 9.81,
    ) -> None:
        self.m1 = float(m1)
        self.m2 = float(m2)
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.g = float(g)

    def derivatives(self, t: float, state: np.ndarray) -> np.ndarray:
        """Return ``[omega1, omega2, alpha1, alpha2]`` from the standard EOM."""
        th1, th2, w1, w2 = state
        m1, m2, l1, l2, g = self.m1, self.m2, self.l1, self.l2, self.g
        delta = th2 - th1
        cos_d = np.cos(delta)
        sin_d = np.sin(delta)

        den1 = (m1 + m2) * l1 - m2 * l1 * cos_d**2
        den2 = (l2 / l1) * den1

        alpha1 = (
            m2 * l1 * w1**2 * sin_d * cos_d
            + m2 * g * np.sin(th2) * cos_d
            + m2 * l2 * w2**2 * sin_d
            - (m1 + m2) * g * np.sin(th1)
        ) / den1

        alpha2 = (
            -m2 * l2 * w2**2 * sin_d * cos_d
            + (m1 + m2)
            * (g * np.sin(th1) * cos_d - l1 * w1**2 * sin_d - g * np.sin(th2))
        ) / den2

        return np.array([w1, w2, alpha1, alpha2])

    def energy(self, state: np.ndarray) -> float:
        """Total mechanical energy ``KE + PE`` (J), with PE zero at the pivot."""
        th1, th2, w1, w2 = state
        m1, m2, l1, l2, g = self.m1, self.m2, self.l1, self.l2, self.g

        # Bob heights relative to the pivot (downward vertical is negative).
        y1 = -l1 * np.cos(th1)
        y2 = y1 - l2 * np.cos(th2)
        pe = m1 * g * y1 + m2 * g * y2

        v1_sq = (l1 * w1) ** 2
        v2_sq = (
            (l1 * w1) ** 2
            + (l2 * w2) ** 2
            + 2 * l1 * l2 * w1 * w2 * np.cos(th1 - th2)
        )
        ke = 0.5 * m1 * v1_sq + 0.5 * m2 * v2_sq
        return ke + pe
