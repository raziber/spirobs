"""Run the configured two-cable tendon-chain simulation and animate it.

Build-up order recommended in the model: (1) FK + springs only, (2) add limits,
(3) add cables. This script exercises the full stack.

Progress is logged at every phase with elapsed times.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable, cast

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _duration(seconds: float) -> str:
    if seconds < 1.0:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60.0:
        return f"{seconds:.2f} s"
    minutes, rem = divmod(seconds, 60.0)
    return f"{int(minutes)}m {rem:.1f}s"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def start_step(label: str) -> float:
    log(f"{label}...")
    return time.time()


def finish_step(label: str, started_at: float, details: str = "") -> None:
    suffix = f" | {details}" if details else ""
    log(f"{label}: done in {_duration(time.time() - started_at)}{suffix}")


_import_started = start_step("Import dependencies")
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon
from scipy.integrate import solve_ivp
finish_step(
    "Import dependencies",
    _import_started,
    f"jax={jax.__version__}, matplotlib={matplotlib.get_backend()}",
)

from model import (
    RobotParams,
    chain_polyline,
    cable_polyline,
    link_frames,
    make_rhs,
    make_rhs_jax,
    make_rhs_np,
    make_static_residual_np,
)
import config

# Re-export the user-edited tension schedules so the rest of the script keeps
# referring to them under stable names.
TensionSchedule = Callable[[Any], Any]
tension_schedule_left = cast(TensionSchedule, config.tension_left)
tension_schedule_right = cast(TensionSchedule, config.tension_right)


def params_from_config() -> RobotParams:
    n = config.N_LINKS
    L = jnp.asarray(config.LINK_LENGTHS)
    m = jnp.asarray(config.LINK_MASSES)
    r = jnp.asarray(config.LINK_COM_OFFSETS)
    Iz = jnp.asarray(config.LINK_INERTIAS)
    k_spring = jnp.asarray(config.SPRING_STIFFNESS)
    e = jnp.asarray(config.CABLE_ECCENTRICITY)

    theta_rest = jnp.zeros(n)
    theta_lim = jnp.deg2rad(config.JOINT_ANGLE_LIMIT_DEG)
    theta_max = jnp.full((n,), theta_lim)
    theta_min = -theta_max

    # Routing: (link_idx, s, e) per row.
    #   row 0      : world frame, motor exit behind the base.
    #   rows 1..n  : guide at the proximal end (s=0) of each link 0..n-1.
    #   row n+1    : anchor at the distal end (s=L[-1]) of the tip link n-1.
    link_idx_col = jnp.concatenate([
        jnp.array([-1.0]),
        jnp.arange(n, dtype=jnp.float32),
        jnp.array([float(n - 1)]),
    ])
    s_col = jnp.concatenate([
        jnp.array([-config.MOTOR_OFFSET]),
        jnp.zeros(n),
        jnp.array([L[-1]]),
    ])
    e_tip = float(config.CABLE_ECCENTRICITY_TIP)
    e_left_col = jnp.concatenate([jnp.array([e[0]]), e, jnp.array([e_tip])])
    e_right_col = -e_left_col
    routing_left = jnp.stack([link_idx_col, s_col, e_left_col], axis=1)
    routing_right = jnp.stack([link_idx_col, s_col, e_right_col], axis=1)

    return RobotParams(
        n=n,
        L=L, m=m, r=r, Iz=Iz,
        k_spring=k_spring,
        theta_rest=theta_rest,
        theta_min=theta_min, theta_max=theta_max,
        damping_alpha=config.DAMPING_ALPHA,
        # Per-joint k_stop so the limit-penalty timescale scales with each
        # joint's natural frequency. A global `ratio * max(k_spring)` would
        # make the tip joints' limits 1000x stiffer than their dynamics,
        # forcing micro-steps when a tip joint hits its limit.
        k_stop=config.LIMIT_PENALTY_RATIO * k_spring,
        routing_left=routing_left,
        routing_right=routing_right,
    )


def run_static(
    params: RobotParams,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    xtol: float = 1e-6,
):
    """Quasi-static solve: for each sample time, root-find the equilibrium pose.

    Valid when the per-joint damping ratio is >> 1 (the inertia/transient
    contribution decays well within one sample interval), which holds for the
    default geometric-scaling parameters by ~5-50x. Cost is roughly
    (n_frames * ~5 RHS evals) instead of (~thousands of RHS evals from RK45),
    so for n=25 this is ~100x faster than `run_numpy` end-to-end.
    """
    from scipy.optimize import root
    from types import SimpleNamespace

    step = start_step("Build static residual")
    residual = make_static_residual_np(
        params, tension_schedule_left, tension_schedule_right,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
    )
    finish_step("Build static residual", step)
    n = params.n
    ts = np.linspace(0.0, t_end, n_frames)
    thetas = np.zeros((n, len(ts)))
    theta_prev = np.zeros(n)
    total_nfev = 0
    n_warn = 0

    step = start_step(f"Solve static poses ({len(ts)} frames)")
    for i, t in enumerate(ts):
        sol = root(residual, theta_prev, args=(float(t),),
                   method='hybr', options={'xtol': xtol})
        # hybr returns success=False with ier=3 when the iterate stops moving
        # at machine precision -- that's a converged solution, not a failure.
        # Only warn on genuine divergence (max-iter, singular Jacobian).
        if not sol.success and 'xtol' not in sol.message and n_warn < 5:
            log(f"Static solve warning: t={t:.3f}s | {sol.message}")
            n_warn += 1
        theta_prev = sol.x
        thetas[:, i] = sol.x
        total_nfev += int(sol.nfev)
    finish_step(
        f"Solve static poses ({len(ts)} frames)",
        step,
        f"{total_nfev} residual evals, {total_nfev / len(ts):.1f}/frame",
    )

    y = np.vstack([thetas, np.zeros_like(thetas)])  # thetadot kept zero for plotting compat
    return SimpleNamespace(
        t=ts, y=y, success=True, message='quasi-static',
        nfev=total_nfev, njev=0,
    )


def run_numpy(
    params: RobotParams,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    method: str = 'RK45',
    rtol: float = config.RTOL,
    atol: float = config.ATOL,
):
    """Pure-numpy + scipy path. No compile step. Best for n >= ~15."""
    step = start_step("Build NumPy RHS")
    rhs = make_rhs_np(
        params, tension_schedule_left, tension_schedule_right,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
    )
    finish_step("Build NumPy RHS", step)
    n = params.n
    y0 = np.zeros(2 * n)

    counter = {'n': 0, 't_last': time.time(), 't_max': 0.0}
    PROGRESS_EVERY = 5000

    def wrapped(t, y):
        counter['n'] += 1
        if counter['n'] % PROGRESS_EVERY == 0:
            counter['t_max'] = max(counter['t_max'], float(t))
            now = time.time()
            if now - counter['t_last'] > 1.0:
                rate = PROGRESS_EVERY / (now - counter['t_last'] + 1e-9)
                log(f"Integrating: t={counter['t_max']:.3f}/{t_end:.1f}s | "
                    f"rhs={counter['n']} | {rate:.0f}/s")
                counter['t_last'] = now
        return rhs(t, y)

    step_label = f"Integrate ODE ({method})"
    step = start_step(f"{step_label} rtol={rtol:g} atol={atol:g}")
    t_eval = np.linspace(0.0, t_end, n_frames)
    sol = solve_ivp(
        wrapped, (0.0, t_end), y0,
        method=method, t_eval=t_eval,
        rtol=rtol, atol=atol,
    )
    finish_step(
        step_label,
        step,
        f"success={sol.success}, rhs={sol.nfev}, frames={len(sol.t)}, {sol.message}",
    )
    return sol


def run_diffrax(
    params: RobotParams,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    rtol: float = config.RTOL,
    atol: float = config.ATOL,
    max_steps: int = config.MAX_STEPS,
):
    """Diffrax integration: the whole ODE loop runs inside one jit'd kernel,
    so there's no Python <-> JAX overhead per step."""
    import diffrax
    import equinox as eqx
    from types import SimpleNamespace

    step = start_step("Build Diffrax RHS")
    rhs_fn = make_rhs_jax(
        params, tension_schedule_left, tension_schedule_right,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
        include_coriolis=config.INCLUDE_CORIOLIS,
    )
    term = diffrax.ODETerm(rhs_fn)
    # Tsit5 is explicit 4(5) RK. With the joint-limit smoothing, the dynamics
    # are now C^infinity, and Tsit5 typically wins over implicit methods for
    # this kind of mildly stiff smooth problem because there's no per-step
    # Newton solve.
    solver = diffrax.Tsit5()
    controller = diffrax.PIDController(rtol=rtol, atol=atol)
    ts = jnp.linspace(0.0, t_end, n_frames)
    saveat = diffrax.SaveAt(ts=ts)
    y0 = jnp.zeros(2 * params.n)
    finish_step("Build Diffrax RHS", step)

    @eqx.filter_jit
    def integrate(y0_):
        return diffrax.diffeqsolve(
            term, solver,
            t0=0.0, t1=t_end, dt0=1e-4, y0=y0_,
            saveat=saveat,
            stepsize_controller=controller,
            max_steps=max_steps,
        )

    step = start_step("Trace, compile, and integrate Diffrax")
    sol_dx = integrate(y0)
    assert sol_dx.ts is not None
    assert sol_dx.ys is not None
    sol_dx.ys.block_until_ready()                  # force completion before timing
    finish_step(
        "Trace, compile, and integrate Diffrax",
        step,
        f"result={sol_dx.result}, steps={int(sol_dx.stats['num_steps'])}",
    )

    # Pack into a scipy-OdeResult-like namespace so the rest of the script
    # doesn't care which solver produced it.
    return SimpleNamespace(
        t=np.asarray(sol_dx.ts),
        y=np.asarray(sol_dx.ys).T,
        success=True,
        message=str(sol_dx.result),
        nfev=int(sol_dx.stats['num_steps']),
        njev=int(sol_dx.stats.get('num_jacobian_evaluations', 0)),
    )


def run_scipy(
    params: RobotParams,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    method: str = 'Radau',
    rtol: float = config.RTOL,
    atol: float = config.ATOL,
):
    step = start_step("Build JAX RHS and Jacobian")
    rhs_raw, jac_raw = make_rhs(params, tension_schedule_left, tension_schedule_right)
    finish_step("Build JAX RHS and Jacobian", step)
    n = params.n
    y0 = np.zeros(2 * n)

    step = start_step("Compile JAX RHS")
    _ = rhs_raw(0.0, y0)
    finish_step("Compile JAX RHS", step)

    step = start_step("Compile JAX Jacobian")
    _ = jac_raw(0.0, y0)
    finish_step("Compile JAX Jacobian", step)

    # Wrap RHS with a progress counter. Check time only every N calls so the
    # counter itself doesn't dominate when the integrator takes tiny steps.
    counter = {'n': 0, 't_last': time.time(), 't_max': 0.0}
    PROGRESS_EVERY = 5000

    def rhs(t, y):
        counter['n'] += 1
        if counter['n'] % PROGRESS_EVERY == 0:
            counter['t_max'] = max(counter['t_max'], float(t))
            now = time.time()
            if now - counter['t_last'] > 1.0:
                rate = PROGRESS_EVERY / (now - counter['t_last'] + 1e-9)
                log(f"Integrating: t={counter['t_max']:.3f}/{t_end:.1f}s | "
                    f"rhs={counter['n']} | {rate:.0f}/s")
                counter['t_last'] = now
        return rhs_raw(t, y)

    step_label = f"Integrate ODE ({method}, JAX)"
    step = start_step(f"{step_label} rtol={rtol:g} atol={atol:g}")
    t_eval = np.linspace(0.0, t_end, n_frames)
    sol = solve_ivp(
        rhs, (0.0, t_end), y0,
        method=method, jac=jac_raw, t_eval=t_eval,
        rtol=rtol, atol=atol,
    )
    finish_step(
        step_label,
        step,
        f"success={sol.success}, rhs={sol.nfev}, jac={sol.njev}, frames={len(sol.t)}, {sol.message}",
    )
    return sol


def _per_link_float_array(value, n: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape == (n,):
        return arr
    raise ValueError(f"{name} must be a scalar or an array with shape ({n},)")


def _link_shape_vertices_local(params: RobotParams) -> np.ndarray:
    """Return per-link polygon vertices in local (s, e) coordinates."""
    points = np.asarray(config.LINK_SHAPE_POINTS, dtype=float)
    if points.ndim == 2 and points.shape[1] == 2:
        points = np.broadcast_to(points[None, :, :], (params.n, points.shape[0], 2))
    elif points.ndim == 3 and points.shape[0] == params.n and points.shape[2] == 2:
        pass
    else:
        raise ValueError(
            "LINK_SHAPE_POINTS must have shape (P, 2) or "
            f"({params.n}, P, 2)"
        )

    points = np.array(points, dtype=float, copy=True)
    coord_mode = getattr(config, 'LINK_SHAPE_COORDS', 'normalized')
    if coord_mode == 'meters':
        return points
    if coord_mode == 'proximal_meters':
        scales = _per_link_float_array(
            getattr(
                config,
                'LINK_SHAPE_SCALES',
                np.asarray(params.L, dtype=float) / float(params.L[0]),
            ),
            params.n,
            'LINK_SHAPE_SCALES',
        )
        return points * scales[:, None, None]
    if coord_mode != 'normalized':
        raise ValueError(
            'LINK_SHAPE_COORDS must be "normalized", "meters", '
            'or "proximal_meters"'
        )

    lengths = np.asarray(params.L, dtype=float)
    half_widths = _per_link_float_array(
        getattr(config, 'LINK_SHAPE_HALF_WIDTHS', config.CABLE_ECCENTRICITY),
        params.n,
        'LINK_SHAPE_HALF_WIDTHS',
    )

    local = np.empty_like(points)
    local[:, :, 0] = points[:, :, 0] * lengths[:, None]
    local[:, :, 1] = points[:, :, 1] * half_widths[:, None]
    return local


def _link_shape_vertices_world(
    theta: jnp.ndarray,
    params: RobotParams,
    local_vertices: np.ndarray,
) -> np.ndarray:
    ox, oy, phi = link_frames(theta, params)
    ox = np.asarray(ox, dtype=float)[:, None]
    oy = np.asarray(oy, dtype=float)[:, None]
    cphi = np.cos(np.asarray(phi, dtype=float))[:, None]
    sphi = np.sin(np.asarray(phi, dtype=float))[:, None]
    s = local_vertices[:, :, 0]
    e = local_vertices[:, :, 1]
    x = ox + s * cphi - e * sphi
    y = oy + s * sphi + e * cphi
    return np.stack([x, y], axis=2)


def _build_figure(params: RobotParams, sol):
    n = params.n
    total_L = float(jnp.sum(params.L))
    chain_color = '#0072B2'   # Okabe-Ito blue
    left_color = '#D55E00'    # Okabe-Ito vermillion/orange
    right_color = '#CC79A7'   # Okabe-Ito reddish purple

    link_lengths = np.asarray(params.L, dtype=float)
    point_lengths = np.concatenate([
        link_lengths[:1],
        0.5 * (link_lengths[:-1] + link_lengths[1:]),
        link_lengths[-1:],
    ])
    marker_diameters = 2.0 + 4.5 * point_lengths / link_lengths[0]
    joint_marker_sizes = marker_diameters ** 2
    link_shape_local = _link_shape_vertices_local(params)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[3, 1])
    ax.set_aspect('equal')
    ax.set_xlim(-0.2 * total_L, 1.1 * total_L)
    ax.set_ylim(-0.6 * total_L, 0.6 * total_L)
    ax.grid(True, alpha=0.3)
    ax.set_title('Tendon-driven chain')

    link_shape_patches = []
    for i in range(n):
        patch = Polygon(
            link_shape_local[i],
            closed=True,
            facecolor=chain_color,
            edgecolor=chain_color,
            linewidth=0.9,
            alpha=0.22,
            zorder=2,
        )
        ax.add_patch(patch)
        link_shape_patches.append(patch)

    chain_line, = ax.plot([], [], '-', lw=3.5, color=chain_color, zorder=3)
    joint_markers = ax.scatter(
        np.full(n + 1, np.nan),
        np.full(n + 1, np.nan),
        s=joint_marker_sizes,
        facecolors='white',
        edgecolors=chain_color,
        linewidths=0.8,
        zorder=4,
    )
    cable_L_line, = ax.plot([], [], '-', lw=1.7, color=left_color,
                            alpha=0.85, label='left cable')
    cable_R_line, = ax.plot([], [], '-', lw=1.7, color=right_color,
                            alpha=0.85, label='right cable')
    ax.plot([0, total_L], [0, 0], '--', lw=0.8, color='gray', alpha=0.5)
    ax.legend(loc='lower right')
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                        verticalalignment='top', family='monospace')

    t_dense = np.linspace(sol.t[0], sol.t[-1], 400)
    T_L = np.asarray(tension_schedule_left(jnp.asarray(t_dense)))
    T_R = np.asarray(tension_schedule_right(jnp.asarray(t_dense)))
    ax2.plot(t_dense, T_L, color=left_color, label='T_L')
    ax2.plot(t_dense, T_R, color=right_color, label='T_R')
    ax2.set_xlabel('time [s]')
    ax2.set_ylabel('tension [N]')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    cursor = ax2.axvline(sol.t[0], color='k', lw=0.8, alpha=0.5)

    def set_frame(i):
        theta = jnp.asarray(sol.y[:n, i])
        chain = np.asarray(chain_polyline(theta, params))
        link_shapes = _link_shape_vertices_world(theta, params, link_shape_local)
        cL = np.asarray(cable_polyline(theta, params.routing_left, params))
        cR = np.asarray(cable_polyline(theta, params.routing_right, params))
        for patch, vertices in zip(link_shape_patches, link_shapes):
            patch.set_xy(vertices)
        chain_line.set_data(chain[:, 0], chain[:, 1])
        joint_markers.set_offsets(chain)
        cable_L_line.set_data(cL[:, 0], cL[:, 1])
        cable_R_line.set_data(cR[:, 0], cR[:, 1])
        t = sol.t[i]
        tl = float(tension_schedule_left(jnp.asarray(t)))
        tr = float(tension_schedule_right(jnp.asarray(t)))
        time_text.set_text(f't = {t:5.2f} s\nT_L = {tl:4.2f} N\nT_R = {tr:4.2f} N')
        cursor.set_xdata([t, t])
        return (
            *link_shape_patches,
            chain_line, joint_markers, cable_L_line, cable_R_line, time_text, cursor,
        )

    return fig, set_frame


def show_or_save(
    params: RobotParams,
    sol,
    save_gif: bool = True,
    show_window: bool = False,
) -> None:
    backend = matplotlib.get_backend().lower()
    interactive = backend not in ('agg', 'pdf', 'svg', 'ps')
    log(f"Matplotlib backend: {matplotlib.get_backend()} | interactive={interactive}")

    if save_gif or not interactive:
        step = start_step("Render GIF")
        fig, set_frame = _build_figure(params, sol)
        anim = animation.FuncAnimation(
            fig, set_frame, frames=len(sol.t), interval=30, blit=False, repeat=False,
        )
        out = os.path.join(SCRIPT_DIR, 'simulation.gif')
        anim.save(out, fps=30, writer='pillow')
        plt.close(fig)
        finish_step("Render GIF", step, out)
        if not show_window:
            return

    if not interactive:
        log("Interactive window skipped: backend is non-interactive")
        return

    step = start_step("Open interactive window")
    fig, set_frame = _build_figure(params, sol)
    anim = animation.FuncAnimation(
        fig, set_frame, frames=len(sol.t), interval=30, blit=False, repeat=True,
    )
    plt.tight_layout()
    finish_step("Open interactive window", step)
    plt.show()


if __name__ == '__main__':
    run_started = time.time()
    save_gif = '--no-gif' not in sys.argv and '--no-save' not in sys.argv
    show_window = '--show' in sys.argv
    fast = '--fast' in sys.argv         # very loose tolerances for quick iteration
    use_diffrax = '--diffrax' in sys.argv
    use_scipy_jax = '--scipy-jax' in sys.argv
    # Default to Radau: implicit, stiff-aware. At n=25 with stiff joint-limit
    # penalties + cable nonlinearity, RK45 (explicit) collapses dt to ~1e-5 and
    # takes millions of RHS evals to integrate 8 seconds. Radau steps coarsely
    # through the stiff regions; same problem finishes in ~10 s instead of ~25 min.
    method = (
        'RK45' if '--rk45' in sys.argv else
        'LSODA' if '--lsoda' in sys.argv else
        'DOP853' if '--dop853' in sys.argv else
        'Radau'
    )

    log("Tendon-driven chain simulation")
    log(f"Output: gif={'on' if save_gif else 'off'} | window={'on' if show_window else 'off'}")

    step = start_step("Build robot parameters")
    params = params_from_config()
    link_lengths = np.asarray(params.L)
    link_masses = np.asarray(params.m)
    spring_stiffness = np.asarray(params.k_spring)
    cable_e = np.asarray(config.CABLE_ECCENTRICITY)
    finish_step(
        "Build robot parameters",
        step,
        (
            f"n={params.n}, length={float(jnp.sum(params.L)):.3f}m, "
            f"link={link_lengths[0]:.4f}->{link_lengths[-1]:.4f}m, "
            f"mass={link_masses[0]:.4f}->{link_masses[-1]:.4f}kg, "
            f"k={spring_stiffness[0]:.4g}->{spring_stiffness[-1]:.4g}Nm/rad, "
            f"cable_e={cable_e[0]:.4f}->{cable_e[-1]:.4f}m"
        ),
    )

    rtol = 1e-2 if fast else config.RTOL
    atol = 1e-4 if fast else config.ATOL
    use_static = '--static' in sys.argv
    if use_static:
        sol = run_static(params)
    elif use_diffrax:
        sol = run_diffrax(params, rtol=rtol, atol=atol)
    elif use_scipy_jax:
        sol = run_scipy(params, method=method, rtol=rtol, atol=atol)
    else:
        sol = run_numpy(params, method=method, rtol=rtol, atol=atol)

    if len(getattr(sol, 't', [])) == 0:
        log(f"ERROR: solver produced no steps | {sol.message}")
        log("Try Radau, DOP853, or looser tolerances.")
        sys.exit(1)

    show_or_save(params, sol, save_gif=save_gif, show_window=show_window)
    finish_step("Total run", run_started)
