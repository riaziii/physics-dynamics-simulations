"""Matplotlib animation helpers for the simulation framework.

This module is a *visualization consumer* -- like ``plotting.py`` it only
ever sees the ``(t, history)`` arrays produced by ``simulate.run_simulation``
and knows nothing about how the physics or the integration works.

Layout
------
* ``render_animation`` -- the generic core: wraps ``FuncAnimation``, handles
  export with graceful fallback (ffmpeg MP4 -> Pillow GIF -> display only).
* ``animate_spring_oscillator`` -- a mass on a horizontal spring.
* ``animate_phase_space``      -- a point tracing the position-velocity plane.
* ``animate_orbit``            -- a body orbiting a central mass.
* ``animate_euler_vs_rk4``     -- side-by-side Euler vs RK4 comparison.

Every specific builder follows the same shape: decimate the history, build
the static artists, define an ``update(frame)`` closure, and delegate to
``render_animation``. Each animation carries a title, axis labels, and a live
time counter.

Keep a reference to the returned animation object alive -- if it is garbage
collected the animation stops.
"""
from __future__ import annotations

import os

import matplotlib
import matplotlib.animation as manimation
import matplotlib.pyplot as plt
import numpy as np

# Re-exported so animation scripts can import it from one place.
from .plotting import show_if_interactive  # noqa: F401


# --------------------------------------------------------------------------
# Generic core
# --------------------------------------------------------------------------
def render_animation(fig, update_fn, n_frames, interval=25, save_path=None, fps=30):
    """Build a ``FuncAnimation``, optionally export it, and return the object.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing the artists ``update_fn`` mutates.
    update_fn : callable
        ``update_fn(frame_index) -> iterable_of_artists``.
    n_frames : int
        Number of frames to render.
    interval : int
        Delay between frames in milliseconds (playback speed on screen).
    save_path : str or None
        If given, the animation is exported here (see :func:`export_animation`).
    fps : int
        Frames per second for the exported file.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        The animation object. The caller MUST keep a reference to it alive.
    """
    anim = manimation.FuncAnimation(
        fig, update_fn, frames=n_frames, interval=interval, blit=False
    )
    if save_path:
        export_animation(anim, save_path, fps)
    return anim


def export_animation(anim, save_path, fps=30):
    """Export an animation, degrading gracefully when writers are missing.

    Strategy
    --------
    * ``.mp4`` requested -> use ffmpeg if available; otherwise fall back to a
      sibling ``.gif`` written with Pillow.
    * ``.gif`` requested -> use Pillow if available.
    * no usable writer -> skip export and print exactly which dependency
      would be needed. The animation can still be displayed interactively.
    """
    ext = os.path.splitext(save_path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    if ext == ".mp4":
        if manimation.FFMpegWriter.isAvailable():
            anim.save(save_path, writer=manimation.FFMpegWriter(fps=fps))
            print(f"saved {save_path}")
            return
        gif_path = os.path.splitext(save_path)[0] + ".gif"
        print(
            "ffmpeg not found -- MP4 export unavailable. "
            f"Falling back to GIF: {gif_path}"
        )
        save_path, ext = gif_path, ".gif"

    if ext == ".gif":
        if _pillow_available():
            anim.save(save_path, writer=manimation.PillowWriter(fps=fps))
            print(f"saved {save_path}")
        else:
            print(
                "Pillow not installed -- GIF export unavailable. Install "
                "'pillow' to export GIFs, or 'ffmpeg' to export MP4. The "
                "animation can still be shown interactively with plt.show()."
            )
        return

    print(f"unknown animation extension {ext!r} -- skipping export")


def _pillow_available() -> bool:
    """True if Pillow (used by Matplotlib's GIF writer) can be imported."""
    try:
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def _decimate(t, history, stride):
    """Subsample ``(t, history)`` by ``stride`` so long runs animate smoothly."""
    stride = max(1, int(stride))
    return np.asarray(t)[::stride], np.asarray(history)[::stride]


def _spring_path(x_start, x_end, y=0.0, n_coils=14, coil_height=0.22, n_samples=260):
    """Return ``(xs, ys)`` for a smooth sinusoidal spring between two x positions.

    Short straight "lead" segments join the wall and the mass to the coiled
    section; the coils themselves are a sine wave, which reads as a rounded,
    spring-like helix rather than a hard zigzag. The coil pitch stretches and
    compresses automatically as ``x_end`` moves with the mass.
    """
    length = x_end - x_start
    lead = min(0.25, abs(length) * 0.15)  # straight segment at each end
    coil_start = x_start + lead
    coil_end = x_end - lead
    if coil_end <= coil_start:
        # Spring compressed too far to draw coils -- fall back to a line.
        return np.array([x_start, x_end]), np.array([float(y), float(y)])
    xs_coil = np.linspace(coil_start, coil_end, n_samples)
    phase = np.linspace(0.0, n_coils * 2.0 * np.pi, n_samples)
    ys_coil = y + coil_height * np.sin(phase)
    xs = np.concatenate(([x_start], xs_coil, [x_end]))
    ys = np.concatenate(([float(y)], ys_coil, [float(y)]))
    return xs, ys


def _time_box(ax):
    """Add a styled text artist in the top-left corner for a live time counter."""
    return ax.text(
        0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85),
    )


# --------------------------------------------------------------------------
# Specific animations
# --------------------------------------------------------------------------
def animate_spring_oscillator(
    t, history, title="Oscillator", x_index=0,
    wall_x=-3.0, equilibrium_x=0.0, stride=3,
    interval=25, save_path=None, fps=30,
):
    """Animate a 1D mass on a horizontal spring anchored to a wall.

    The mass position on screen is ``equilibrium_x + displacement``, where the
    displacement is column ``x_index`` of the state history. Works for the
    simple, damped, and driven oscillators alike -- a damped run visibly
    settles toward equilibrium, a driven run settles into steady-state
    oscillation.

    The wall is anchored at ``wall_x``, but is automatically shifted further
    left if the motion would otherwise compress the spring through it, so a
    minimum spring length is always preserved.

    Returns
    -------
    (anim, fig) : the animation object (keep it alive) and its figure.
    """
    t, history = _decimate(t, history, stride)
    disp = history[:, x_index]
    mass_x = equilibrium_x + disp
    half = 0.25  # half-width of the square mass
    max_d = max(0.5, float(np.max(np.abs(disp))) * 1.15)

    # Keep the wall to the left of the mass at all times: if the motion would
    # compress the spring past the wall, push the wall left so a minimum
    # spring length always remains (matters for large-amplitude driven runs).
    min_spring_length = 0.6
    min_mass_left = equilibrium_x + float(np.min(disp)) - half
    wall_x = min(wall_x, min_mass_left - min_spring_length)

    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    ax.set_xlim(wall_x - 0.5, equilibrium_x + max_d + 0.9)
    ax.set_ylim(-1.2, 1.2)
    ax.set_yticks([])
    ax.set_xlabel("position (m)")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)

    # Static scenery: wall and equilibrium reference line.
    ax.plot([wall_x, wall_x], [-0.8, 0.8], color="black", lw=5, solid_capstyle="butt")
    ax.axvline(equilibrium_x, color="gray", ls="--", lw=1, alpha=0.7)

    spring_line, = ax.plot([], [], color="slategray", lw=1.8)
    mass = plt.Rectangle((0, -half), 2 * half, 2 * half,
                         fc="steelblue", ec="black", zorder=3)
    ax.add_patch(mass)
    time_text = _time_box(ax)

    def update(frame):
        mx = mass_x[frame]
        sx, sy = _spring_path(wall_x, mx - half)
        spring_line.set_data(sx, sy)
        mass.set_x(mx - half)
        time_text.set_text(f"t = {t[frame]:6.2f} s\nx = {disp[frame]:+.3f} m")
        return spring_line, mass, time_text

    fig.tight_layout()
    anim = render_animation(fig, update, len(t), interval, save_path, fps)
    return anim, fig


def animate_phase_space(
    t, history, title="Phase space", x_index=0, v_index=1, stride=3,
    interval=25, save_path=None, fps=30,
):
    """Animate a point tracing the position-velocity (phase) plane.

    A closed loop that retraces itself indicates a conserved orbit; a slow
    spiral indicates the integrator is gaining or losing energy over time.

    Returns
    -------
    (anim, fig)
    """
    t, history = _decimate(t, history, stride)
    xs = history[:, x_index]
    vs = history[:, v_index]

    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    pad_x = 0.1 * (np.ptp(xs) + 1e-9)
    pad_v = 0.1 * (np.ptp(vs) + 1e-9)
    ax.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
    ax.set_ylim(vs.min() - pad_v, vs.max() + pad_v)
    ax.set_xlabel("position")
    ax.set_ylabel("velocity")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    trail, = ax.plot([], [], lw=1.3, color="steelblue", label="trajectory")
    head, = ax.plot([], [], "o", color="crimson", ms=7, label="state")
    ax.legend(loc="upper right")
    time_text = _time_box(ax)

    def update(frame):
        trail.set_data(xs[: frame + 1], vs[: frame + 1])
        head.set_data([xs[frame]], [vs[frame]])
        time_text.set_text(f"t = {t[frame]:6.2f} s")
        return trail, head, time_text

    fig.tight_layout()
    anim = render_animation(fig, update, len(t), interval, save_path, fps)
    return anim, fig


def animate_orbit(
    t, history, title="Orbital motion", x_index=0, y_index=1, stride=3,
    interval=25, save_path=None, fps=30,
):
    """Animate a body orbiting a central mass fixed at the origin.

    The trailing line shows the path swept so far; the live ``|r|`` readout
    makes radius drift (a numerical artifact) directly visible.

    Returns
    -------
    (anim, fig)
    """
    t, history = _decimate(t, history, stride)
    xs = history[:, x_index]
    ys = history[:, y_index]

    fig, ax = plt.subplots(figsize=(6, 6))
    lim = max(float(np.max(np.abs(xs))), float(np.max(np.abs(ys)))) * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    ax.scatter([0.0], [0.0], s=160, color="orange", zorder=2, label="central body")
    trail, = ax.plot([], [], lw=1.1, color="steelblue", label="trajectory")
    body, = ax.plot([], [], "o", color="crimson", ms=8, zorder=3, label="orbiting body")
    ax.legend(loc="upper right")
    time_text = _time_box(ax)

    def update(frame):
        trail.set_data(xs[: frame + 1], ys[: frame + 1])
        body.set_data([xs[frame]], [ys[frame]])
        r = float(np.hypot(xs[frame], ys[frame]))
        time_text.set_text(f"t = {t[frame]:6.2f} s\n|r| = {r:.4f}")
        return trail, body, time_text

    fig.tight_layout()
    anim = render_animation(fig, update, len(t), interval, save_path, fps)
    return anim, fig


def animate_euler_vs_rk4(
    t, hist_euler, hist_rk4, kind="orbit", title=None, stride=2,
    interval=25, save_path=None, fps=30,
):
    """Side-by-side animation of one system integrated with Euler vs RK4.

    Both panels share identical axis limits (computed across *both* runs) so
    that numerical drift is obvious: under ``kind="orbit"`` the Euler body
    spirals outward while RK4 holds its orbit; under ``kind="phase"`` the
    Euler loop opens up while RK4's stays closed.

    Parameters
    ----------
    t : array
        Time array (shared by both runs).
    hist_euler, hist_rk4 : arrays
        State histories from the two integrators, same shape.
    kind : {"orbit", "phase"}
        ``"orbit"`` plots state columns 0,1 as an x-y trajectory with a
        central body; ``"phase"`` plots them as a position-velocity plane.

    Returns
    -------
    (anim, fig)
    """
    if kind not in ("orbit", "phase"):
        raise ValueError(f"kind must be 'orbit' or 'phase', got {kind!r}")

    stride = max(1, int(stride))
    t = np.asarray(t)[::stride]
    hist_euler = np.asarray(hist_euler)[::stride]
    hist_rk4 = np.asarray(hist_rk4)[::stride]

    ix, iy = 0, 1
    if kind == "orbit":
        xlabel, ylabel = "x", "y"
    else:
        xlabel, ylabel = "position", "velocity"

    all_x = np.concatenate([hist_euler[:, ix], hist_rk4[:, ix]])
    all_y = np.concatenate([hist_euler[:, iy], hist_rk4[:, iy]])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    panels = []
    for label, hist, ax in (("Euler", hist_euler, axes[0]),
                            ("RK4", hist_rk4, axes[1])):
        if kind == "orbit":
            lim = max(float(np.max(np.abs(all_x))),
                      float(np.max(np.abs(all_y)))) * 1.1
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.scatter([0.0], [0.0], s=130, color="orange", zorder=2)
        else:
            px = 0.1 * (np.ptp(all_x) + 1e-9)
            py = 0.1 * (np.ptp(all_y) + 1e-9)
            ax.set_xlim(all_x.min() - px, all_x.max() + px)
            ax.set_ylim(all_y.min() - py, all_y.max() + py)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(label)
        ax.grid(True, alpha=0.3)
        trail, = ax.plot([], [], lw=1.1, color="steelblue")
        head, = ax.plot([], [], "o", color="crimson", ms=7)
        panels.append((hist, trail, head))

    fig.suptitle(title or f"Euler vs RK4 -- {kind} view", fontsize=13)
    time_text = fig.text(0.5, 0.02, "", ha="center", fontsize=10)

    def update(frame):
        updated = []
        for hist, trail, head in panels:
            trail.set_data(hist[: frame + 1, ix], hist[: frame + 1, iy])
            head.set_data([hist[frame, ix]], [hist[frame, iy]])
            updated.extend((trail, head))
        time_text.set_text(f"t = {t[frame]:6.2f} s")
        updated.append(time_text)
        return updated

    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    anim = render_animation(fig, update, len(t), interval, save_path, fps)
    return anim, fig
