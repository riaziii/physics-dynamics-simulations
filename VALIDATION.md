# Validation

This document explains how the simulations are checked for correctness. The
framework is validated four ways: **analytical comparison**, **conservation
laws**, **convergence-order measurement**, and **dimensional/unit checks**.
All numbers below were produced by the scripts in `experiments/` and are
re-checked by the suite in `tests/`.

---

## 1. Analytical solution comparison

### Simple harmonic oscillator

The undamped oscillator `m x'' + k x = 0` has the exact solution

```
x(t) = x₀ cos(ω t) + (v₀ / ω) sin(ω t),    ω = √(k/m)
```

implemented as `SimpleHarmonicOscillator.analytic(t, state0)`. Every
integrated trajectory is compared against it directly.

Measured final-position error at `dt = 0.1`, `duration = 40 s`, `x₀ = 1`,
`v₀ = 0`:

| Integrator | Final `|x|` error |
|---|---|
| Euler | `3.45` (completely diverged) |
| RK4 | `2.66e-05` |

This is the strongest single check: a sign error or an off-by-one in the
update would make RK4 fail to match the closed form.

### Circular orbit

For inverse-square gravity, a body launched at radius `r` with speed
`v = √(μ/r)` perpendicular to the radius must trace an exact circle of
constant radius `r` and period `T = 2π √(r³/μ)`. `OrbitalSystem.circular_state(r)`
constructs that initial condition; `orbital_stability.py` confirms the radius
stays constant under RK4 (max deviation `1.3e-06` over 20 orbits) while Euler
spirals out to radius `3.37`.

---

## 2. Conservation-law checks

For systems with no damping and no drive, total energy is a conserved
quantity, so its drift is a direct, system-agnostic measure of integrator
error. `energy_drift_analysis.py` measures the maximum relative drift
`max|E − E₀| / |E₀|`:

| System | Settings | Euler drift | RK4 drift |
|---|---|---|---|
| Simple harmonic oscillator | `dt=0.05`, `t=60 s` | `1.9e+01` | `2.6e-07` |
| Circular orbit | `dt=0.02`, `t=80 s` | `5.4e-01` | `7.1e-09` |

Euler's energy error grows roughly linearly with simulated time; RK4 keeps it
small and bounded over the same span. The tests
`test_energy_drift_worse_for_euler_*` assert this ordering, and
`test_orbital_radius_stable_with_rk4` asserts the orbit radius holds to better
than `1e-3`.

The damped and driven oscillators are deliberately **not** energy-conserving;
for them, validation relies on the qualitative checks (energy decays
monotonically for the damped case; the driven case settles to a steady-state
amplitude at the drive frequency) and on the sign checks below.

---

## 3. Convergence-order measurement

`timestep_sensitivity.py` sweeps `dt` over `[0.4 … 0.0125]` and fits the slope
of `log(error)` vs. `log(dt)`. The theoretical global-error orders are
`O(dt)` for Euler and `O(dt⁴)` for RK4.

| `dt` | Euler error | RK4 error |
|---|---|---|
| 0.4 | `4.0e+01` | `4.3e-03` |
| 0.2 | `6.1e+00` | `2.7e-04` |
| 0.1 | `1.7e+00` | `1.7e-05` |
| 0.05 | `6.5e-01` | `1.0e-06` |
| 0.025 | `2.8e-01` | `6.5e-08` |
| 0.0125 | `1.3e-01` | `4.1e-09` |

Measured slopes: **RK4 ≈ 4.0** (matches theory closely). **Euler ≈ 1.6** over
the full range — the coarsest timesteps are far outside the asymptotic regime
(Euler error of `40` means the solution has effectively blown up), which
inflates the fitted slope. Restricting the fit to the three finest timesteps
gives a slope near `1`, as theory predicts. The lesson is itself a validation
point: **convergence order is only meaningful asymptotically, at small `dt`.**

---

## 4. Dimensional and unit checks

The framework uses SI units throughout (m, kg, s, rad). Consistency is
enforced structurally and checked in `tests/test_systems.py`:

* **State-derivative consistency** — `derivatives()` returns
  `[velocity, acceleration]` for oscillators and
  `[vx, vy, ax, ay]` for the orbit. `test_sho_derivative_first_component_is_velocity`
  confirms the first slot is literally the velocity passed in.
* **Force-term magnitude** — the SHO acceleration must equal `−(k/m)·x`
  exactly (`test_sho_acceleration_is_restoring` checks both sign and value);
  the orbital acceleration magnitude must equal `μ/r²`
  (`test_orbital_acceleration_points_inward`).
* **Sign conventions** —
  * SHO/spring force is *restoring*: acceleration opposes displacement.
  * Damping force *opposes velocity*: with `x = 0`, acceleration sign is
    opposite to `v` (`test_damped_oscillator_removes_energy`).
  * Gravity is *attractive*: acceleration points toward the origin
    (`test_orbital_acceleration_points_inward`).
  * The drive term enters at full amplitude `F₀/m` at `t = 0`
    (`test_driven_oscillator_drive_enters_at_t0`).
* **Energy formulas** — kinetic `½mv²` and potential `½kx²` (oscillators) or
  `−μ/r` (orbit) are dimensionally consistent; the conservation checks above
  would fail loudly if a term were mis-scaled.

---

## Limitations of Euler and RK4

### Forward Euler

* **Only first-order accurate** — halving `dt` only halves the error, so
  acceptable accuracy demands very small timesteps and many steps.
* **Not energy-preserving** — it systematically injects energy into
  oscillatory and orbital systems. Phase-space loops spiral outward; bound
  orbits drift to ever-larger radii. No timestep makes this *qualitatively*
  correct over long horizons — it only delays the divergence.
* **Conditionally stable** — for stiff or fast-oscillating systems, a
  too-large `dt` causes unbounded blow-up rather than gentle inaccuracy.

### Classic RK4

* **Four derivative evaluations per step** — ~4× the per-step cost of Euler
  (usually well worth it).
* **Still not symplectic** — RK4 conserves energy *extremely well* but not
  *exactly*. Over very long integrations (millions of orbits) a slow secular
  energy drift remains. For long-horizon orbital mechanics a symplectic
  integrator (velocity-Verlet, leapfrog) is the right tool — see
  `PROJECT_PLAN.md`, Milestone 5.
* **Fixed timestep here** — this implementation does not adapt `dt`. Systems
  with widely varying timescales (e.g. a highly eccentric orbit) would benefit
  from an adaptive scheme such as RK45.
* **Chaotic systems** — for the double pendulum, *no* fixed-order integrator
  keeps a single trajectory accurate for long: trajectories diverge
  exponentially. There, energy conservation is the meaningful validation
  metric, not pointwise trajectory match.

---

## 5. Animation as a qualitative check

The scripts in `animations/` are a *qualitative* validation aid — a complement
to the quantitative checks above, not a replacement.

### What animations reveal that static plots hide

* **The shape of the transient.** A driven oscillator's static end-state plot
  shows the steady-state amplitude; the animation shows the *messy interference*
  between natural and driven response before it settles. The path *to*
  steady state is invisible in a single snapshot.
* **Rate and direction of drift.** A phase-space PNG shows a thick smear where
  a loop should be; the animation shows whether the trajectory spirals *outward*
  (energy gain) or *inward* (energy loss), and how fast — information that an
  overplotted static curve compresses away.
* **Non-uniform motion.** The orbit animation makes Kepler's second law
  self-evident: the body visibly accelerates near periapsis and slows at
  apoapsis. A static ellipse shows the path but not the changing speed along it.

### Numerical artifacts visible in Euler integration

Running `animate_euler_vs_rk4.py` on a circular orbit makes Euler's failure
modes directly watchable:

* The orbiting body **spirals outward** instead of closing its circle — the
  visual signature of energy being injected every step.
* The drift is **monotonic and cumulative**: each orbit is visibly larger than
  the last, matching the roughly linear-in-time energy growth measured in
  Section 2.
* The body also **speeds up** as it spirals out, because the spurious energy
  goes partly into kinetic energy — a behaviour easy to miss in a static plot.

### Why RK4 gives better qualitative trajectory stability

In the same side-by-side animation, the RK4 panel holds a **visually stationary
circle** for the full run. Its O(dt⁴) error is small enough that the spurious
energy change per orbit is below the line width — so the trajectory *looks*
exactly like the conserved physical orbit it approximates. The contrast is the
point: same system, same timestep, same initial condition — only the integrator
differs, and the difference is plainly visible.

### Limits of animation as validation

* **Not quantitative.** An animation can show *that* a trajectory drifts, not
  *by how much*. Every numerical claim in this document is still backed by a
  measured value from `tests/` or `experiments/` — the animation only makes the
  conclusion legible.
* **Frame decimation.** Animations subsample the history (a `stride` parameter)
  for smooth playback, so they do not display every integration step. Fast
  sub-stride oscillations can be missed; the underlying simulation is unaffected.
* **Perception is not proof.** "Looks stable" depends on run length, axis
  limits, and timestep. A too-short Euler run can look fine; only the
  quantitative drift measurement settles it.
* **No analytic overlay.** The animations show the simulated trajectory alone,
  not the exact solution beside it. Pointwise correctness is established by the
  analytic comparison in Section 1, not here.

---

## Reproducing these results

```bash
pip install -r requirements.txt
python tests/test_systems.py
python tests/test_integrators.py
python tests/test_conservation.py
python experiments/compare_euler_rk4_oscillator.py
python experiments/timestep_sensitivity.py
python experiments/orbital_stability.py
python experiments/energy_drift_analysis.py
python animations/animate_euler_vs_rk4.py   # and the other animations/ scripts
```

All 14 unit tests pass; the experiment scripts print the numbers tabulated
above and write figures to `figures/`; the animation scripts write MP4 or GIF
files to `outputs/animations/` (GIF when ffmpeg is unavailable).
