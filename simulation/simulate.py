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
from matplotlib.patches import Circle
from matplotlib.patches import Polygon
from scipy.integrate import odeint
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, root
finish_step(
    "Import dependencies",
    _import_started,
    f"jax={jax.__version__}, matplotlib={matplotlib.get_backend()}",
)

from model import (
    CylinderObjectParams,
    LinkContactParams,
    RobotParams,
    SelfContactParams,
    chain_polyline,
    cable_polyline,
    link_frames,
    make_rhs,
    make_rhs_jax_contact,
    make_rhs_jax,
    make_cable_torque_numba,
    make_fixed_step_numba_integrator,
    make_rhs_numba,
    make_rhs_np,
    make_static_residual_np,
    max_self_penetration_details_np,
    max_self_penetration_np,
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

    friction_velocity_scale = float(config.CABLE_FRICTION_VELOCITY_SCALE)
    if friction_velocity_scale <= 0.0:
        raise ValueError("CABLE_FRICTION_VELOCITY_SCALE must be positive")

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
        cable_link_mu=float(config.CABLE_LINK_FRICTION_COEFF),
        cable_friction_velocity_scale=friction_velocity_scale,
    )


def object_params_from_config() -> CylinderObjectParams | None:
    if not getattr(config, 'OBJECT_ENABLED', False):
        return None
    return CylinderObjectParams(
        radius=float(config.OBJECT_RADIUS),
        mass=float(config.OBJECT_MASS),
        table_mu=float(config.TABLE_FRICTION_COEFF),
        gravity=float(config.GRAVITY),
        friction_speed_smoothing=float(config.FRICTION_SPEED_SMOOTHING),
        initial_position=np.asarray(config.OBJECT_INITIAL_POSITION, dtype=float),
        initial_velocity=np.asarray(config.OBJECT_INITIAL_VELOCITY, dtype=float),
    )


def link_contact_from_config(params: RobotParams) -> LinkContactParams | None:
    if not getattr(config, 'OBJECT_ENABLED', False):
        return None
    return LinkContactParams(
        local_vertices=_link_shape_vertices_local(params),
        stiffness=float(config.CONTACT_STIFFNESS),
        damping=float(config.CONTACT_DAMPING),
        link_mu=float(config.LINK_OBJECT_FRICTION_COEFF),
    )


def self_contact_from_config(params: RobotParams) -> SelfContactParams | None:
    if not getattr(config, 'SELF_CONTACT_ENABLED', False):
        return None
    min_separation = int(config.SELF_CONTACT_MIN_LINK_SEPARATION)
    if min_separation < 2:
        raise ValueError("SELF_CONTACT_MIN_LINK_SEPARATION must be at least 2")
    values = {
        'SELF_CONTACT_STIFFNESS': float(config.SELF_CONTACT_STIFFNESS),
        'SELF_CONTACT_DAMPING': float(config.SELF_CONTACT_DAMPING),
        'SELF_CONTACT_SPEED_SMOOTHING': float(config.SELF_CONTACT_SPEED_SMOOTHING),
        'SELF_CONTACT_AXIS_SMOOTHING': float(config.SELF_CONTACT_AXIS_SMOOTHING),
        'SELF_CONTACT_SUPPORT_SMOOTHING': float(config.SELF_CONTACT_SUPPORT_SMOOTHING),
        'SELF_CONTACT_MAX_PENETRATION': float(config.SELF_CONTACT_MAX_PENETRATION),
    }
    if any(value <= 0.0 for value in values.values()):
        raise ValueError(f"Self-contact parameters must be positive: {values}")
    return SelfContactParams(
        local_vertices=_link_shape_vertices_local(params),
        stiffness=values['SELF_CONTACT_STIFFNESS'],
        damping=values['SELF_CONTACT_DAMPING'],
        friction_mu=float(config.SELF_CONTACT_FRICTION_COEFF),
        speed_smoothing=values['SELF_CONTACT_SPEED_SMOOTHING'],
        axis_smoothing=values['SELF_CONTACT_AXIS_SMOOTHING'],
        support_smoothing=values['SELF_CONTACT_SUPPORT_SMOOTHING'],
        min_link_separation=min_separation,
    )


def run_static(
    params: RobotParams,
    self_contact: SelfContactParams | None = None,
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
        self_contact=self_contact,
    )
    finish_step("Build static residual", step)
    n = params.n
    ts = np.linspace(0.0, t_end, n_frames)
    thetas = np.zeros((n, len(ts)))
    theta_prev = np.zeros(n)
    total_nfev = 0
    n_warn = 0
    max_residual = 0.0
    max_residual_time = 0.0

    step = start_step(f"Solve static poses ({len(ts)} frames)")
    for i, t in enumerate(ts):
        sol = root(residual, theta_prev, args=(float(t),),
                   method='hybr', options={'xtol': xtol})
        residual_norm = float(np.linalg.norm(residual(sol.x, float(t)), ord=np.inf))
        # hybr returns success=False with ier=3 when the iterate stops moving
        # at machine precision -- that's a converged solution, not a failure.
        # Only warn on genuine divergence (max-iter, singular Jacobian).
        if not sol.success and 'xtol' not in sol.message and n_warn < 5:
            log(f"Static solve warning: t={t:.3f}s | {sol.message}")
            n_warn += 1
        theta_prev = sol.x
        thetas[:, i] = sol.x
        total_nfev += int(sol.nfev)
        if not np.isfinite(residual_norm):
            raise RuntimeError(f"Static solve produced a non-finite residual at t={t:.3f}s")
        if residual_norm > max_residual:
            max_residual = residual_norm
            max_residual_time = float(t)
    finish_step(
        f"Solve static poses ({len(ts)} frames)",
        step,
        f"{total_nfev} residual evals, {total_nfev / len(ts):.1f}/frame, "
        f"max_residual={max_residual:.3g}Nm at t={max_residual_time:.3f}s",
    )
    residual_limit = float(config.STATIC_MAX_TORQUE_RESIDUAL)
    if max_residual > residual_limit:
        raise RuntimeError(
            f"Static equilibrium invariant failed: {max_residual:.6g}Nm residual "
            f"at t={max_residual_time:.3f}s exceeds {residual_limit:.6g}Nm"
        )

    y = np.vstack([thetas, np.zeros_like(thetas)])  # thetadot kept zero for plotting compat
    return SimpleNamespace(
        t=ts, y=y, success=True, message='quasi-static',
        nfev=total_nfev, njev=0,
    )


def run_numpy(
    params: RobotParams,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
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
        object_params=object_params,
        link_contact=link_contact,
        self_contact=self_contact,
    )
    finish_step("Build NumPy RHS", step)
    n = params.n
    y0 = np.zeros(2 * n + (4 if object_params is not None else 0))
    if object_params is not None:
        y0[2 * n:2 * n + 2] = object_params.initial_position
        y0[2 * n + 2:2 * n + 4] = object_params.initial_velocity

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


def run_numba(
    params: RobotParams,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    method: str = 'RK45',
    rtol: float = config.RTOL,
    atol: float = config.ATOL,
):
    """SciPy solver with a Numba-compiled RHS core."""
    step = start_step("Build Numba RHS")
    rhs = make_rhs_numba(
        params,
        tension_schedule_left,
        tension_schedule_right,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
        object_params=object_params,
        link_contact=link_contact,
        self_contact=self_contact,
    )
    finish_step("Build Numba RHS", step)

    n = params.n
    y0 = np.zeros(2 * n + (4 if object_params is not None else 0))
    if object_params is not None:
        y0[2 * n:2 * n + 2] = object_params.initial_position
        y0[2 * n + 2:2 * n + 4] = object_params.initial_velocity

    step = start_step("Compile Numba RHS")
    _ = rhs(0.0, y0)
    finish_step("Compile Numba RHS", step)

    counter = {'n': 0, 't_last': time.time(), 't_max': 0.0}
    PROGRESS_EVERY = 10000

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

    step_label = f"Integrate ODE ({method}, Numba)"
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


def run_numba_fixed(
    params: RobotParams,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    max_dt: float = config.NUMBA_CONTACT_DT,
):
    """Bounded-work compiled RK4 path for the nonsmooth contact equations."""
    from types import SimpleNamespace

    if max_dt <= 0.0:
        raise ValueError("NUMBA_CONTACT_DT must be positive")

    n = params.n
    y0 = np.zeros(2 * n + (4 if object_params is not None else 0))
    if object_params is not None:
        y0[2 * n:2 * n + 2] = object_params.initial_position
        y0[2 * n + 2:2 * n + 4] = object_params.initial_velocity

    frame_dt = t_end / max(n_frames - 1, 1)
    substeps_per_frame = max(1, int(np.ceil(frame_dt / max_dt)))
    dt = frame_dt / substeps_per_frame
    total_steps = substeps_per_frame * max(n_frames - 1, 0)
    half_times = np.linspace(0.0, t_end, 2 * total_steps + 1)
    tension_left_half_steps = np.asarray(
        tension_schedule_left(jnp.asarray(half_times)), dtype=np.float64,
    )
    tension_right_half_steps = np.asarray(
        tension_schedule_right(jnp.asarray(half_times)), dtype=np.float64,
    )

    step = start_step("Build compiled contact integrator")
    integrate = make_fixed_step_numba_integrator(
        params,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
        object_params=object_params,
        link_contact=link_contact,
        self_contact=self_contact,
        projection_tolerance=config.NUMBA_CONTACT_PROJECTION_TOL,
        projection_iterations=config.NUMBA_CONTACT_PROJECTION_ITERS,
    )
    finish_step("Build compiled contact integrator", step)

    step_label = "Compile and integrate contact ODE (RK4, Numba)"
    step = start_step(
        f"{step_label} dt={dt:g}, steps={total_steps}"
    )
    ys = integrate(
        y0, tension_left_half_steps, tension_right_half_steps,
        dt, substeps_per_frame,
    )
    finish_step(
        step_label, step,
        f"rhs={4 * total_steps}, frames={n_frames}",
    )
    finite = bool(np.all(np.isfinite(ys)))
    return SimpleNamespace(
        t=np.linspace(0.0, t_end, n_frames),
        y=ys.T,
        success=finite,
        message=f'numba-fixed-rk4 dt={dt:g}' if finite else f'non-finite state at dt={dt:g}',
        nfev=4 * total_steps,
        njev=0,
    )


def run_numba_implicit(
    params: RobotParams,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    substeps_per_frame: int = config.NUMBA_IMPLICIT_SUBSTEPS_PER_FRAME,
):
    """L-stable stepping with hard joint bounds and bounded nonlinear solves."""
    from dataclasses import replace
    from types import SimpleNamespace

    solver_params = replace(
        params, k_stop=jnp.zeros_like(params.k_stop),
    )
    rhs = make_rhs_numba(
        solver_params, tension_schedule_left, tension_schedule_right,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
        object_params=object_params, link_contact=link_contact,
        self_contact=self_contact,
    )
    n = params.n
    y = np.zeros(2 * n + (4 if object_params is not None else 0))
    if object_params is not None:
        y[2 * n:2 * n + 2] = object_params.initial_position
        y[2 * n + 2:2 * n + 4] = object_params.initial_velocity
    _ = rhs(0.0, y)

    ts = np.linspace(0.0, t_end, n_frames)
    ys = np.empty((n_frames, y.size))
    ys[0] = y
    dt = (ts[1] - ts[0]) / substeps_per_frame if n_frames > 1 else 0.0
    total_nfev = 0
    q_lower = np.asarray(params.theta_min, dtype=float)
    q_upper = np.asarray(params.theta_max, dtype=float)
    if object_params is not None:
        q_lower = np.concatenate([q_lower, np.full(2, -np.inf)])
        q_upper = np.concatenate([q_upper, np.full(2, np.inf)])
    success = True
    message = "completed"
    started = start_step(
        f"Integrate contact ODE (backward Euler, Numba) dt={dt:g}"
    )
    for frame_i in range(1, n_frames):
        for substep_i in range(substeps_per_frame):
            t_next = ts[frame_i - 1] + (substep_i + 1) * dt
            y_previous = y.copy()
            if object_params is None:
                q_previous = y_previous[:n].copy()
                v_previous = y_previous[n:2 * n].copy()
            else:
                q_previous = np.concatenate([
                    y_previous[:n], y_previous[2 * n:2 * n + 2],
                ])
                v_previous = np.concatenate([
                    y_previous[n:2 * n], y_previous[2 * n + 2:2 * n + 4],
                ])

            step_nfev = [0]

            def residual(q_candidate):
                step_nfev[0] += 1
                v_candidate = (q_candidate - q_previous) / dt
                state_candidate = np.empty_like(y_previous)
                state_candidate[:n] = q_candidate[:n]
                state_candidate[n:2 * n] = v_candidate[:n]
                if object_params is not None:
                    state_candidate[2 * n:2 * n + 2] = q_candidate[n:n + 2]
                    state_candidate[2 * n + 2:2 * n + 4] = v_candidate[n:n + 2]
                derivative = rhs(t_next, state_candidate)
                acceleration = derivative[n:2 * n]
                if object_params is not None:
                    acceleration = np.concatenate([
                        acceleration, derivative[2 * n + 2:2 * n + 4],
                    ])
                equation_residual = (
                    q_candidate - q_previous - dt * v_previous
                    - dt * dt * acceleration
                )
                # Natural-map residual for unilateral hard joint bounds. It is
                # zero both for free motion and when the required constraint
                # reaction points inward from an active limit.
                projected_target = np.minimum(
                    np.maximum(
                        q_candidate[:n] - equation_residual[:n],
                        q_lower[:n],
                    ),
                    q_upper[:n],
                )
                equation_residual[:n] = q_candidate[:n] - projected_target
                return equation_residual

            q_guess = np.minimum(
                np.maximum(q_previous + dt * v_previous, q_lower + 1e-12),
                q_upper - 1e-12,
            )
            result = root(
                residual, q_guess, method='hybr',
                options={'xtol': 1e-8, 'maxfev': 300},
            )
            residual_inf = float(np.max(np.abs(result.fun)))
            acceptable_residual = residual_inf <= 1e-7
            if not result.success or not acceptable_residual:
                result = least_squares(
                    residual, result.x, method='trf', x_scale='jac',
                    ftol=1e-9, xtol=1e-9, gtol=1e-9,
                    max_nfev=120,
                )
                residual_inf = float(np.max(np.abs(result.fun)))
                acceptable_residual = residual_inf <= 1e-7
            total_nfev += step_nfev[0]
            if (
                (not result.success and not acceptable_residual)
                or not np.all(np.isfinite(result.x))
            ):
                success = False
                message = (
                    f"nonlinear solve failed at t={t_next:.6f}s "
                    f"(residual={residual_inf:.3g}): {result.message}"
                )
                break
            q = np.minimum(np.maximum(np.asarray(result.x), q_lower), q_upper)
            v = (q - q_previous) / dt
            y[:n] = q[:n]
            y[n:2 * n] = v[:n]
            if object_params is not None:
                y[2 * n:2 * n + 2] = q[n:n + 2]
                y[2 * n + 2:2 * n + 4] = v[n:n + 2]
        ys[frame_i] = y
        if not success:
            ys[frame_i:] = y
            break
        if frame_i % 25 == 0:
            log(
                f"Implicit stepping: t={ts[frame_i]:.3f}/{t_end:.1f}s | "
                f"nonlinear_rhs={total_nfev}"
            )
    finish_step(
        "Integrate contact ODE (backward Euler, Numba)", started,
        f"success={success}, rhs={total_nfev}, frames={n_frames}",
    )
    return SimpleNamespace(
        t=ts, y=ys.T, success=success, message=message,
        nfev=total_nfev, njev=0,
    )


def run_mujoco_contact(
    params: RobotParams,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
):
    from mujoco_backend import run_mujoco

    local_vertices = _link_shape_vertices_local(params)
    step = start_step("Build MuJoCo model and compile cable forces")
    cable_torque = make_cable_torque_numba(params)
    zero = np.zeros(params.n)
    _ = cable_torque(zero, zero, 0.0, 0.0)
    finish_step("Build MuJoCo model and compile cable forces", step)

    step = start_step(
        f"Integrate rigid contact (MuJoCo implicitfast) "
        f"max_dt={config.MUJOCO_TIMESTEP:g}"
    )
    sol = run_mujoco(
        params, config, local_vertices, cable_torque,
        tension_schedule_left, tension_schedule_right,
        t_end, n_frames, config.MUJOCO_TIMESTEP,
    )
    finish_step(
        "Integrate rigid contact (MuJoCo implicitfast)", step,
        (
            f"success={sol.success}, steps={sol.nfev}, frames={len(sol.t)}, "
            f"max_contacts={sol.max_contacts}"
        ),
    )
    return sol


def run_numba_odeint(
    params: RobotParams,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    rtol: float = config.RTOL,
    atol: float = config.ATOL,
):
    """Fast LSODA path using scipy.odeint plus the Numba RHS core."""
    from types import SimpleNamespace

    step = start_step("Build Numba RHS")
    rhs = make_rhs_numba(
        params,
        tension_schedule_left,
        tension_schedule_right,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
        object_params=object_params,
        link_contact=link_contact,
        self_contact=self_contact,
    )
    finish_step("Build Numba RHS", step)

    n = params.n
    y0 = np.zeros(2 * n + (4 if object_params is not None else 0))
    if object_params is not None:
        y0[2 * n:2 * n + 2] = object_params.initial_position
        y0[2 * n + 2:2 * n + 4] = object_params.initial_velocity

    step = start_step("Compile Numba RHS")
    _ = rhs(0.0, y0)
    finish_step("Compile Numba RHS", step)

    def wrapped(y, t):
        return rhs(t, y)

    ts = np.linspace(0.0, t_end, n_frames)
    step = start_step(f"Integrate ODE (odeint LSODA, Numba) rtol={rtol:g} atol={atol:g}")
    y, info = odeint(
        wrapped,
        y0,
        ts,
        rtol=rtol,
        atol=atol,
        mxstep=config.MAX_STEPS,
        full_output=True,
    )
    message = str(info.get('message', ''))
    success = 'successful' in message.lower()
    nfe = int(np.asarray(info.get('nfe', [0]))[-1])
    finish_step(
        "Integrate ODE (odeint LSODA, Numba)",
        step,
        f"success={success}, rhs={nfe}, frames={len(ts)}, {message}",
    )
    return SimpleNamespace(
        t=ts,
        y=y.T,
        success=success,
        message=message,
        nfev=nfe,
        njev=int(np.asarray(info.get('nje', [0]))[-1]),
    )


def run_diffrax(
    params: RobotParams,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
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
    if object_params is None:
        rhs_fn = make_rhs_jax(
            params, tension_schedule_left, tension_schedule_right,
            limit_smoothing=config.LIMIT_SMOOTHING_RAD,
            include_coriolis=config.INCLUDE_CORIOLIS,
            self_contact=self_contact,
        )
    else:
        rhs_fn = make_rhs_jax_contact(
            params,
            tension_schedule_left,
            tension_schedule_right,
            object_params,
            link_contact,
            self_contact,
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
    y0 = jnp.zeros(2 * params.n + (4 if object_params is not None else 0))
    if object_params is not None:
        y0 = y0.at[2 * params.n:2 * params.n + 2].set(jnp.asarray(object_params.initial_position))
        y0 = y0.at[2 * params.n + 2:2 * params.n + 4].set(jnp.asarray(object_params.initial_velocity))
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


def run_jax_fixed(
    params: RobotParams,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    max_dt: float = config.JAX_FIXED_DT,
):
    """Compiled fixed-step RK4 path for fast previews of the full ODE."""
    from types import SimpleNamespace

    step = start_step("Build JAX full-state RHS")
    rhs_fn = make_rhs_jax_contact(
        params,
        tension_schedule_left,
        tension_schedule_right,
        object_params,
        link_contact,
        self_contact,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
        include_coriolis=config.INCLUDE_CORIOLIS,
    )
    finish_step("Build JAX full-state RHS", step)

    n = params.n
    y0 = jnp.zeros(2 * n + (4 if object_params is not None else 0))
    if object_params is not None:
        y0 = y0.at[2 * n:2 * n + 2].set(jnp.asarray(object_params.initial_position))
        y0 = y0.at[2 * n + 2:2 * n + 4].set(jnp.asarray(object_params.initial_velocity))

    frame_dt = t_end / max(n_frames - 1, 1)
    substeps_per_frame = max(1, int(np.ceil(frame_dt / max_dt)))
    dt = frame_dt / substeps_per_frame
    total_steps = substeps_per_frame * max(n_frames - 1, 0)

    @jax.jit
    def integrate(y0_):
        def rk4_step(carry, _):
            y, t = carry
            k1 = rhs_fn(t, y, None)
            k2 = rhs_fn(t + 0.5 * dt, y + 0.5 * dt * k1, None)
            k3 = rhs_fn(t + 0.5 * dt, y + 0.5 * dt * k2, None)
            k4 = rhs_fn(t + dt, y + dt * k3, None)
            y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return (y_next, t + dt), None

        def frame_step(carry, _):
            carry, _ = jax.lax.scan(rk4_step, carry, None, length=substeps_per_frame)
            y, _ = carry
            return carry, y

        (_, _), ys_tail = jax.lax.scan(frame_step, (y0_, 0.0), None, length=max(n_frames - 1, 0))
        return jnp.concatenate([y0_[None, :], ys_tail], axis=0)

    step = start_step(
        f"Trace, compile, and integrate JAX RK4 "
        f"(dt={dt:g}, steps={total_steps})"
    )
    ys = integrate(y0)
    ys.block_until_ready()
    finish_step("Trace, compile, and integrate JAX RK4", step)
    ys_np = np.asarray(ys)
    finite = bool(np.all(np.isfinite(ys_np)))
    if not finite:
        log("WARNING: JAX RK4 produced non-finite values; reduce JAX_FIXED_DT or use --numba.")

    return SimpleNamespace(
        t=np.linspace(0.0, t_end, n_frames),
        y=ys_np.T,
        success=finite,
        message=f'jax-fixed-rk4 dt={dt:g}' if finite else f'jax-fixed-rk4 non-finite dt={dt:g}',
        nfev=4 * total_steps,
        njev=0,
    )


def run_scipy(
    params: RobotParams,
    self_contact: SelfContactParams | None = None,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    method: str = 'Radau',
    rtol: float = config.RTOL,
    atol: float = config.ATOL,
):
    step = start_step("Build JAX RHS and Jacobian")
    rhs_raw, jac_raw = make_rhs(
        params, tension_schedule_left, tension_schedule_right, self_contact=self_contact,
    )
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


def validate_self_contact_trajectory(params, self_contact, sol):
    """Reject solver output with material link-link penetration."""
    if self_contact is None:
        return 0.0
    maximum = 0.0
    maximum_time = float(sol.t[0])
    maximum_pair = None
    for frame_i, t in enumerate(sol.t):
        penetration, pair = max_self_penetration_details_np(
            sol.y[:params.n, frame_i], params, self_contact,
        )
        if penetration > maximum:
            maximum = penetration
            maximum_time = float(t)
            maximum_pair = pair
    tolerance = float(config.SELF_CONTACT_MAX_PENETRATION)
    log(
        f"Self-contact validation: max_penetration={1e3 * maximum:.3f}mm "
        f"at t={maximum_time:.3f}s, pair={maximum_pair}, "
        f"limit={1e3 * tolerance:.3f}mm"
    )
    if maximum > tolerance:
        raise RuntimeError(
            f"Self-contact invariant failed: {1e3 * maximum:.3f}mm penetration "
            f"at t={maximum_time:.3f}s exceeds {1e3 * tolerance:.3f}mm"
        )
    return maximum


def _build_figure(params: RobotParams, sol):
    n = params.n
    total_L = float(jnp.sum(params.L))
    has_object = sol.y.shape[0] >= 2 * n + 4
    object_radius = float(getattr(config, 'OBJECT_RADIUS', 0.0))
    chain_color = '#0072B2'   # Okabe-Ito blue
    left_color = '#D55E00'    # Okabe-Ito vermillion/orange
    right_color = '#CC79A7'   # Okabe-Ito reddish purple
    object_color = '#009E73'  # Okabe-Ito bluish green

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
    x_min = -0.2 * total_L
    x_max = 1.1 * total_L
    y_min = -0.6 * total_L
    y_max = 0.6 * total_L
    if has_object:
        object_positions = sol.y[2 * n:2 * n + 2, :]
        x_min = min(x_min, float(np.min(object_positions[0])) - 3.0 * object_radius)
        x_max = max(x_max, float(np.max(object_positions[0])) + 3.0 * object_radius)
        y_min = min(y_min, float(np.min(object_positions[1])) - 3.0 * object_radius)
        y_max = max(y_max, float(np.max(object_positions[1])) + 3.0 * object_radius)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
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
    object_patch = None
    object_trace = None
    if has_object:
        object_patch = Circle(
            (np.nan, np.nan),
            object_radius,
            facecolor=object_color,
            edgecolor='black',
            linewidth=1.0,
            alpha=0.72,
            zorder=5,
            label='cylinder',
        )
        ax.add_patch(object_patch)
        object_trace, = ax.plot([], [], '-', lw=1.0, color=object_color, alpha=0.45)
    ax.plot([0, total_L], [0, 0], '--', lw=0.8, color='gray', alpha=0.5)
    ax.legend(loc='lower right')
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                        verticalalignment='top', family='monospace')

    t_dense = np.linspace(sol.t[0], sol.t[-1], 400)
    T_L = np.asarray(tension_schedule_left(jnp.asarray(t_dense)))
    T_R = np.asarray(tension_schedule_right(jnp.asarray(t_dense)))
    ax2.plot(t_dense, T_L, color=left_color, label='T_L')
    ax2.plot(t_dense, T_R, color=right_color, label='T_R')
    if has_object:
        object_speeds = np.linalg.norm(sol.y[2 * n + 2:2 * n + 4, :], axis=0)
        ax2.plot(sol.t, object_speeds, color=object_color, label='object speed [m/s]')
    ax2.set_xlabel('time [s]')
    ax2.set_ylabel('tension [N] / speed [m/s]')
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
        object_speed_text = ''
        extra_artists = []
        if has_object:
            obj_pos = sol.y[2 * n:2 * n + 2, i]
            obj_vel = sol.y[2 * n + 2:2 * n + 4, i]
            assert object_patch is not None
            assert object_trace is not None
            object_patch.center = (float(obj_pos[0]), float(obj_pos[1]))
            object_trace.set_data(sol.y[2 * n, :i + 1], sol.y[2 * n + 1, :i + 1])
            object_speed_text = f'\nv_obj = {np.linalg.norm(obj_vel):4.3f} m/s'
            extra_artists.extend([object_patch, object_trace])
        t = sol.t[i]
        tl = float(tension_schedule_left(jnp.asarray(t)))
        tr = float(tension_schedule_right(jnp.asarray(t)))
        time_text.set_text(
            f't = {t:5.2f} s\nT_L = {tl:4.2f} N\nT_R = {tr:4.2f} N'
            f'{object_speed_text}'
        )
        cursor.set_xdata([t, t])
        return (
            *link_shape_patches,
            chain_line, joint_markers, cable_L_line, cable_R_line,
            *extra_artists, time_text, cursor,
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

    if not save_gif and not show_window:
        log("Render skipped: gif=off and window=off")
        return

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
    use_jax_fixed = '--jax-fixed' in sys.argv
    use_scipy_jax = '--scipy-jax' in sys.argv
    use_numpy = '--numpy' in sys.argv
    use_static = '--static' in sys.argv
    use_numba = (
        '--numba' in sys.argv
        or not any((use_static, use_jax_fixed, use_diffrax, use_scipy_jax, use_numpy))
    )
    # Default solve_ivp paths to Radau: implicit, stiff-aware. At n=25 with
    # stiff joint-limit penalties + cable nonlinearity, RK45 (explicit)
    # collapses dt to ~1e-5 and takes millions of RHS evals to integrate 8
    # seconds. Radau steps coarsely through the stiff regions.
    method = (
        'RK45' if '--rk45' in sys.argv else
        'LSODA' if '--lsoda' in sys.argv else
        'DOP853' if '--dop853' in sys.argv else
        'BDF' if '--bdf' in sys.argv else
        'Radau'
    )
    explicit_solve_ivp_method = any(
        flag in sys.argv
        for flag in ('--rk45', '--lsoda', '--dop853', '--bdf', '--radau')
    )

    log("Tendon-driven chain simulation")
    log(f"Output: gif={'on' if save_gif else 'off'} | window={'on' if show_window else 'off'}")

    step = start_step("Build robot parameters")
    params = params_from_config()
    object_params = object_params_from_config()
    link_contact = link_contact_from_config(params) if object_params is not None else None
    self_contact = self_contact_from_config(params)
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
            f"cable_e={cable_e[0]:.4f}->{cable_e[-1]:.4f}m, "
            f"cable_mu={params.cable_link_mu:.2f}"
        ),
    )
    if object_params is not None:
        log(
            "Object enabled: "
            f"radius={object_params.radius:.3f}m, mass={object_params.mass:.3f}kg, "
            f"x0={object_params.initial_position}, v0={object_params.initial_velocity}, "
            f"table_mu={object_params.table_mu:.2f}, link_mu={config.LINK_OBJECT_FRICTION_COEFF:.2f}"
        )
    if self_contact is not None:
        log(
            "Self-contact enabled: "
            f"rigid_default=yes, legacy_k={self_contact.stiffness:.0f}N/m, "
            f"mu={self_contact.friction_mu:.2f}, "
            f"skip={self_contact.min_link_separation - 1} neighbor(s)"
        )

    rtol = 1e-2 if fast else config.RTOL
    atol = 1e-4 if fast else config.ATOL
    if use_static:
        if object_params is not None:
            log("Object dynamics skipped in --static mode; use --numba or --numpy for contact.")
        sol = run_static(params, self_contact=self_contact)
    elif use_jax_fixed:
        sol = run_jax_fixed(
            params,
            object_params=object_params,
            link_contact=link_contact,
            self_contact=self_contact,
        )
    elif use_numba:
        # Adaptive finite-difference Jacobians can stall at SAT contact-axis
        # switches. The default contact path runs the same RHS in one compiled,
        # bounded-work RK4 loop. Explicit solver flags remain available for
        # comparison and debugging.
        if self_contact is not None and not explicit_solve_ivp_method:
            sol = run_mujoco_contact(params)
        elif explicit_solve_ivp_method:
            sol = run_numba(
                params,
                object_params=object_params,
                link_contact=link_contact,
                self_contact=self_contact,
                method=method,
                rtol=rtol,
                atol=atol,
            )
        else:
            sol = run_numba_odeint(
                params,
                object_params=object_params,
                link_contact=link_contact,
                self_contact=self_contact,
                rtol=rtol,
                atol=atol,
            )
    elif use_diffrax:
        sol = run_diffrax(
            params,
            object_params=object_params,
            link_contact=link_contact,
            self_contact=self_contact,
            rtol=rtol,
            atol=atol,
        )
    elif use_scipy_jax:
        if object_params is not None:
            log("Object dynamics skipped in --scipy-jax mode; use --numba or --numpy for contact.")
        sol = run_scipy(
            params, self_contact=self_contact, method=method, rtol=rtol, atol=atol,
        )
    else:
        sol = run_numpy(
            params,
            object_params=object_params,
            link_contact=link_contact,
            self_contact=self_contact,
            method=method,
            rtol=rtol,
            atol=atol,
        )

    if len(getattr(sol, 't', [])) == 0:
        log(f"ERROR: solver produced no steps | {sol.message}")
        log("Try Radau, DOP853, or looser tolerances.")
        sys.exit(1)
    if not getattr(sol, 'success', True):
        log(f"ERROR: solver did not finish cleanly | {sol.message}")
        sys.exit(1)

    validate_self_contact_trajectory(params, self_contact, sol)
    show_or_save(params, sol, save_gif=save_gif, show_window=show_window)
    finish_step("Total run", run_started)
