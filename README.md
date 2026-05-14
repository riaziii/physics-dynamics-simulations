# Physics-Based Dynamics Simulations

A small, modular Python framework for simulating classical dynamic systems —
oscillators and orbital motion — and for **comparing numerical integration
methods** (Euler vs. RK4) on timestep sensitivity, trajectory stability, and
accumulated error.

Built with **Python + NumPy + Matplotlib** only.

---

## Motivation

This project models oscillators, orbital motion, and other dynamic systems
using a reusable simulation framework. It exists to demonstrate three things
concretely:

1. **A state-vector architecture** — physics, numerics, and visualization are
   three independent layers that compose freely.
2. **Euler and RK4 integration** implemented behind one shared interface, so
   the *same* system can be run with either method and the results compared
   directly.
3. **Quantified integration error** — timestep sensitivity, trajectory
   stability, and energy drift are measured against analytical solutions and
   conservation laws, not just eyeballed.

The aim is a polished, self-contained reference implementation with
documentation, runnable visual demos, and validation notes.

---

## Architecture

Three decoupled layers, each ignorant of the others' internals:

```
systems.py        integrators.py + simulate.py        plotting.py
---------         ----------------------------        ----------
knows physics  ->  knows numerics / time-stepping  ->  knows visualization
derivatives()      euler_step / rk4_step               consumes (t, history)
energy()           run_simulation(...)                 arrays only
```

* **`src/systems.py`** — each system exposes `derivatives(t, state)` (the
  equations of motion) and `energy(state)`. State is packed into a single
  NumPy vector: `[x, v]` for 1D oscillators, `[x, y, vx, vy]` for orbits,
  `[θ1, θ2, ω1, ω2]` for the double pendulum.
* **`src/integrators.py`** — `euler_step` and `rk4_step` share the identical
  signature `step(deriv_fn, t, state, dt) -> new_state`, so they are fully
  interchangeable. They contain no physics.
* **`src/simulate.py`** — `run_simulation(system, state0, dt, duration,
  integrator)` is the glue: it loops a chosen integrator over a chosen
  system and returns `(t, history)`.
* **`src/plotting.py`** — turns result arrays into time-series, phase-space,
  orbital-trajectory, and energy-drift plots.

This is the "state-vector architecture for force updates, motion, and
visualization logic" — adding a new system means writing one class; it
immediately works with both integrators, the runner, and every plot.

---

## Euler vs. RK4

Both methods advance a state vector `y` given its derivative
`f(t, y) = dy/dt`.

### Forward Euler

```
y_{n+1} = y_n + dt · f(t_n, y_n)
```

One derivative evaluation per step. **First-order accurate**: global error
scales as `O(dt)`. Simple and cheap, but it systematically *adds* energy to
oscillatory and orbital systems — phase-space loops spiral outward and orbits
drift to larger radii.

### Classic Runge–Kutta (RK4)

```
k1 = f(t,          y)
k2 = f(t + dt/2,   y + dt/2 · k1)
k3 = f(t + dt/2,   y + dt/2 · k2)
k4 = f(t + dt,     y + dt · k3)
y_{n+1} = y_n + (dt/6)·(k1 + 2·k2 + 2·k3 + k4)
```

Four derivative evaluations per step. **Fourth-order accurate**: global error
scales as `O(dt⁴)`. ~4× the cost of Euler per step, but vastly more accurate
and far better behaved on conservative systems.

### Measured difference (from the experiments)

| Metric | Euler | RK4 |
|---|---|---|
| SHO final-position error (`dt=0.1`, `t=40 s`) | `3.4` | `2.7e-05` |
| Convergence order (measured) | ~1 (asymptotic) | ~4.0 |
| Circular-orbit radius after 20 orbits (`dt=0.05`, ideal = 1.0) | `3.37` | `1.0` (dev `1.3e-06`) |
| SHO relative energy drift (`dt=0.05`, `t=60 s`) | `1.9e+01` | `2.6e-07` |

---

## Installation

Requires Python 3.10+ with NumPy and Matplotlib.

```bash
pip install -r requirements.txt
```

## Running the simulations

All experiment scripts can be run from the project root and write PNGs into
`figures/`:

```bash
python experiments/compare_euler_rk4_oscillator.py
python experiments/timestep_sensitivity.py
python experiments/orbital_stability.py
python experiments/energy_drift_analysis.py
```

### Running the tests

The test suite depends only on NumPy/Matplotlib and runs without pytest:

```bash
python tests/test_systems.py
python tests/test_integrators.py
python tests/test_conservation.py
```

(`pytest` will also discover them if you have it installed.)

### Minimal use as a library

```python
import numpy as np
from src.systems import SimpleHarmonicOscillator
from src.simulate import run_simulation
from src.plotting import plot_phase_space

system = SimpleHarmonicOscillator(mass=1.0, k=1.0)
t, history = run_simulation(system, state0=[1.0, 0.0],
                            dt=0.05, duration=20.0, integrator="rk4")
plot_phase_space(history, title="SHO phase space")
```

---

## What each experiment / plot demonstrates

| Script | Plots produced | What it shows |
|---|---|---|
| `compare_euler_rk4_oscillator.py` | time-series overlay vs. analytic; phase-space portraits | Euler spirals outward (gains energy); RK4 tracks the exact closed loop |
| `timestep_sensitivity.py` | log-log error vs. `dt` | Slopes reveal convergence order: ~1 for Euler, ~4 for RK4 |
| `orbital_stability.py` | Euler vs. RK4 orbit trajectories; radius vs. time | A circular orbit stays circular under RK4; Euler's radius blows up |
| `energy_drift_analysis.py` | relative energy error vs. time (SHO and orbit) | Euler's energy error grows with time; RK4's stays orders of magnitude smaller |

Plot types (in `src/plotting.py`):

* **Time-series** — each state component vs. time.
* **Phase-space** — position vs. velocity; a closed loop = conserved orbit, a
  spiral = energy gain/loss.
* **Orbital trajectory** — 2D `x`–`y` path with the central body at the origin.
* **Energy drift** — `(E − E₀)/|E₀|` vs. time; the cleanest single diagnostic
  of integrator quality on conservative systems.

---

## Animated Demos

Static plots show the *result* of a simulation; animations show the *process* —
how the mass actually moves, how an orbit is swept out, how numerical error
accumulates frame by frame. The animation layer (`src/animation.py`) is a new
visualization consumer alongside `plotting.py`: it only sees the `(t, history)`
arrays from `run_simulation` and knows nothing about the physics or the
integrators.

### Running the animations

Each script can be run from the project root. It opens an interactive window
(if a GUI backend is available) **and** exports a file to `outputs/animations/`:

```bash
python animations/animate_simple_oscillator.py
python animations/animate_damped_oscillator.py
python animations/animate_driven_oscillator.py
python animations/animate_orbit.py
python animations/animate_euler_vs_rk4.py
```

### What each animation shows

| Script | What you see | Physical idea demonstrated |
|---|---|---|
| `animate_simple_oscillator.py` | A mass on a horizontal spring swinging with **constant amplitude** | An undamped oscillator conserves energy — the motion never decays |
| `animate_damped_oscillator.py` | The same spring, amplitude **shrinking each cycle** until the mass rests at equilibrium | A damper continuously removes mechanical energy from the system |
| `animate_driven_oscillator.py` | A mass starting at rest, a **messy transient**, then a clean **steady-state** oscillation at the drive frequency | A driven damped system forgets its initial conditions and locks onto the drive (here tuned to resonance) |
| `animate_orbit.py` | A body tracing an **ellipse** around a central mass — fast near the body, slow far away | Inverse-square gravity and Kepler's laws; a bound orbit closes on itself under RK4 |
| `animate_euler_vs_rk4.py` | Two panels, same circular orbit and timestep: **Euler spirals outward**, **RK4 holds its circle** | Integrator choice is physics-visible — Euler injects spurious energy, RK4 does not |

Every animation carries a title, axis labels, and a live time counter so the
state is readable at any frame.

### Exporting to MP4 / GIF

Export degrades gracefully depending on what is installed (handled by
`export_animation` in `src/animation.py`):

- **MP4** requires **ffmpeg** on the system PATH. If present, scripts write
  `.mp4` directly.
- **GIF** requires **Pillow** (already a Matplotlib dependency). If ffmpeg is
  missing, the scripts **automatically fall back to writing a `.gif`** with the
  same base name.
- If neither writer is available, the scripts skip export, print exactly which
  dependency is needed, and still display the animation interactively.

> In the current environment ffmpeg is not installed, so the scripts export
> **GIFs** (via Pillow) to `outputs/animations/`. To get MP4 output instead,
> install ffmpeg (e.g. `winget install ffmpeg`, `choco install ffmpeg`, or
> `apt install ffmpeg`) and re-run — no code change needed.

---

## Project layout

```
physics-dynamics-simulations/
├── README.md             # this file
├── VALIDATION.md         # how results are validated
├── PROJECT_PLAN.md       # milestones and roadmap
├── requirements.txt
├── src/
│   ├── integrators.py    # euler_step, rk4_step, shared interface
│   ├── systems.py        # SHO, damped, driven, orbital, double pendulum
│   ├── simulate.py       # run_simulation, energy_series
│   ├── plotting.py       # time-series, phase-space, orbit, energy plots
│   └── animation.py      # generic + per-system Matplotlib animations
├── experiments/          # four runnable plot/analysis scripts
├── animations/           # five runnable animation scripts
├── tests/                # unit tests (no pytest required)
├── figures/              # generated plots (gitignored)
└── outputs/animations/   # exported animations — MP4 or GIF (gitignored)
```

---

## Systems included

* **Simple harmonic oscillator** — `m x'' + k x = 0`. Has a closed-form
  solution, so it is the primary accuracy and energy-conservation benchmark.
* **Damped harmonic oscillator** — `m x'' + c x' + k x = 0`. Energy decays
  monotonically.
* **Driven damped oscillator** — `m x'' + c x' + k x = F₀ cos(ω_d t)`. Reaches
  a steady-state oscillation at the drive frequency.
* **2D orbital motion** — inverse-square gravity, `a = −μ r / |r|³`. Conserves
  specific orbital energy; circular and elliptical orbits supported.
* **Double pendulum** — chaotic two-link system, included as a working
  scaffold for visual demos and future extensions.

---

## Future extensions

* **Additional integrators** — symplectic / semi-implicit Euler and
  velocity-Verlet, which conserve energy far better than RK4 for orbital
  mechanics; adaptive-timestep RK45.
* **Richer systems** — N-body gravitation, coupled oscillators, rigid-body
  rotation.
* **Animation** — Matplotlib `FuncAnimation` demos for the orbit and the
  double pendulum.
* **Toward robotics / autonomy simulation** — the state-vector core
  generalizes directly to vehicle and robot dynamics: swap in a bicycle or
  unicycle motion model, add control inputs to the derivative function, and
  the same runner/plotting layers handle trajectory rollout. See
  `PROJECT_PLAN.md` (Milestone 5) for the planned path toward autonomy and
  V2X-style multi-agent simulation.
