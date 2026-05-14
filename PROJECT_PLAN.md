# Project Plan

Roadmap for `physics-dynamics-simulations`, organized into five milestones.
Milestones 1–3 are implemented in this repository; 4–5 are the polish and
extension path.

---

## Milestone 1 — Base simulation framework  ✅

Establish the state-vector architecture and the core simulation loop.

* [x] Shared integrator interface: `step(deriv_fn, t, state, dt) -> new_state`.
* [x] `euler_step` and `rk4_step` implemented behind that interface.
* [x] Physical systems exposing `derivatives(t, state)` and `energy(state)`:
  simple harmonic, damped, and driven oscillators; 2D inverse-square orbit;
  double-pendulum scaffold.
* [x] Generic runner `run_simulation(system, state0, dt, duration, integrator)`
  returning `(t, history)`.
* [x] Clean docstrings and consistent SI units throughout.

**Exit criteria:** any system runs with either integrator through one call;
adding a system requires writing only one class.

---

## Milestone 2 — Validation and error analysis  ✅

Prove the framework is correct, and quantify integrator behaviour.

* [x] Analytical solution for the SHO; integrated trajectories compared to it.
* [x] Conservation checks: energy drift on the SHO and circular orbit.
* [x] Convergence-order measurement via a `dt` sweep (log-log slope fit).
* [x] Unit tests: force-term sign/magnitude, RK4-beats-Euler accuracy, orbital
  radius stability, energy-drift ordering — 14 tests, runnable without pytest.
* [x] `VALIDATION.md` documenting all four validation strategies and the
  limitations of Euler and RK4.

**Exit criteria:** all tests pass; every quantitative claim in the docs is
backed by a script that reproduces it.

---

## Milestone 3 — Visual demos  ✅

Make the behaviour visible and the project self-explanatory.

* [x] Plot library: time-series, phase-space, orbital-trajectory, energy-drift.
* [x] Four runnable experiment scripts, each saving figures to `figures/`:
  `compare_euler_rk4_oscillator`, `timestep_sensitivity`,
  `orbital_stability`, `energy_drift_analysis`.
* [x] Headless-safe plotting (`show_if_interactive`) so scripts run in CI.

**Exit criteria:** a reader can run one command per experiment and see the
Euler-vs-RK4 story in pictures.

---

## Milestone 4 — GitHub polish

Turn a working project into a presentable open-source repository.

* [ ] Commit generated example figures (or a short GIF) into the README so the
  results are visible without running anything.
* [ ] Add a GitHub Actions workflow running the three test files on push.
* [ ] Add badges (CI status, Python version), a `LICENSE`, and a
  `CONTRIBUTING.md`.
* [ ] Optional: package `src/` as an installable module (`pyproject.toml`) so
  `import physics_dynamics` works without path hacks.
* [ ] Method writeup: a short `docs/` note deriving the RK4 stages and the
  energy formulas used.

**Exit criteria:** the repo looks complete on first view — green CI, visible
results, clear license.

---

## Milestone 5 — Future extensions toward robotics / autonomy simulation

The state-vector core was chosen because it generalizes cleanly from physics
toy problems to robot and vehicle dynamics. This milestone is the bridge.

### 5a. Better integrators
* [ ] Symplectic / semi-implicit Euler and velocity-Verlet — near-exact
  long-horizon energy behaviour for orbital and oscillatory systems.
* [ ] Adaptive-timestep RK45 for systems with widely varying timescales.

### 5b. Richer physics
* [ ] N-body gravitation; coupled oscillator chains; 2D rigid-body rotation.
* [ ] Matplotlib `FuncAnimation` demos for the orbit and double pendulum.

### 5c. Toward autonomy — apply robotics software principles
Extending into robot/vehicle simulation should preserve the layering that
makes this framework reusable (the
`robotics-software-principles` view: separation of concerns, stable
interfaces, composability):

* [ ] **Motion models as systems** — add bicycle and unicycle/differential-drive
  models as new `systems.py` classes. They already fit the
  `derivatives(t, state)` contract; state becomes `[x, y, θ, v, ...]`.
* [ ] **Control input as a first-class argument** — generalize the derivative
  signature to `derivatives(t, state, u)` so a controller can be plugged in
  without touching the integrators or the runner. Keep open-loop rollout as
  the `u = 0` default for backward compatibility.
* [ ] **Sensor / actuator boundaries** — model these as explicit interfaces at
  the system edge, so noise and latency can be injected for testing without
  contaminating the clean dynamics core.
* [ ] **Hardware-in-the-loop-friendly structure** — keep the runner agnostic of
  real vs. simulated time so the same loop can later drive a real platform.

### 5d. Multi-agent and V2X-style simulation *(planning only — not core physics)*
Looking further out, the runner could orchestrate **multiple interacting
agents** — the conceptual territory of the `autonomy-v2x-simulation` skill:

* [ ] Step several vehicle-dynamics systems in a shared time loop.
* [ ] Add an inter-agent communication channel (position/intent broadcasts)
  with configurable latency and dropout.
* [ ] Scenario scripting: intersections, platooning, merge conflicts.
* [ ] Safety metrics: time-to-collision, minimum separation, headway.

This subsection is a **roadmap note**, not a commitment to build V2X physics
into this repository — the core project stays focused on classical dynamics
and integration methods. It is recorded here to show the intended trajectory
from "physics simulation framework" to "autonomy simulation framework."

**Exit criteria for Milestone 5:** at least one vehicle motion model runs
through the existing runner with a control input, demonstrating that the
state-vector architecture carried over from physics to robotics unchanged.
