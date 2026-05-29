"""Run a default 5-link, two-cable simulation and animate it.

Build-up order recommended in the model: (1) FK + springs only, (2) add limits,
(3) add cables. This script exercises the full stack.

The first run pays a noticeable JAX JIT-compile cost (tens of seconds).
Progress is logged at every phase with explicit flushes so a silent terminal
means the script crashed, not that it's working.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


log("importing jax / matplotlib (this can take ~10 s on first import)...")
t0 = time.time()
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp
log(f"  imports done in {time.time() - t0:.1f} s. "
    f"jax={jax.__version__}, matplotlib backend={matplotlib.get_backend()}")

from model import (
    RobotParams,
    chain_polyline,
    cable_polyline,
    make_rhs,
    make_rhs_jax,
    make_rhs_np,
)
import config

# Re-export the user-edited tension schedules so the rest of the script keeps
# referring to them under stable names.
tension_schedule_left = config.tension_left
tension_schedule_right = config.tension_right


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


def run_numpy(
    params: RobotParams,
    t_end: float = config.T_END,
    n_frames: int = config.N_FRAMES,
    method: str = 'RK45',
    rtol: float = config.RTOL,
    atol: float = config.ATOL,
):
    """Pure-numpy + scipy path. No compile step. Best for n >= ~15."""
    log("building pure-numpy rhs (no compile step)...")
    rhs = make_rhs_np(
        params, tension_schedule_left, tension_schedule_right,
        limit_smoothing=config.LIMIT_SMOOTHING_RAD,
    )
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
                log(f"  integrating: t_sim={counter['t_max']:.3f}/{t_end:.1f} s, "
                    f"rhs calls={counter['n']}, {rate:.0f}/s")
                counter['t_last'] = now
        return rhs(t, y)

    log(f"starting solve_ivp (method={method}, rtol={rtol:g}, atol={atol:g})...")
    t_eval = np.linspace(0.0, t_end, n_frames)
    t0 = time.time()
    sol = solve_ivp(
        wrapped, (0.0, t_end), y0,
        method=method, t_eval=t_eval,
        rtol=rtol, atol=atol,
    )
    log(f"  solve_ivp done in {time.time() - t0:.1f} s")
    log(f"  success={sol.success}  message={sol.message}")
    log(f"  rhs evals={sol.nfev}  steps stored={len(sol.t)}")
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
    so there's no Python ↔ JAX overhead per step."""
    import diffrax
    import equinox as eqx
    from types import SimpleNamespace

    log("building rhs (pure JAX) and compiling diffrax solve...")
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

    @eqx.filter_jit
    def integrate(y0_):
        return diffrax.diffeqsolve(
            term, solver,
            t0=0.0, t1=t_end, dt0=1e-4, y0=y0_,
            saveat=saveat,
            stepsize_controller=controller,
            max_steps=max_steps,
        )

    log("first call: tracing + compiling (this is the only slow step)...")
    t0 = time.time()
    sol_dx = integrate(y0)
    sol_dx.ys.block_until_ready()                  # force completion before timing
    log(f"  trace + compile + integrate in {time.time() - t0:.2f} s")
    log(f"  diffrax result: {sol_dx.result}  steps_taken={int(sol_dx.stats['num_steps'])}")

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
    log("building RHS + Jacobian (lazy; first call compiles)...")
    rhs_raw, jac_raw = make_rhs(params, tension_schedule_left, tension_schedule_right)
    n = params.n
    y0 = np.zeros(2 * n)

    log("warming up JIT: calling RHS once...")
    t0 = time.time()
    _ = rhs_raw(0.0, y0)
    log(f"  RHS compiled + first call in {time.time() - t0:.1f} s")

    log("warming up JIT: calling Jacobian once...")
    t0 = time.time()
    _ = jac_raw(0.0, y0)
    log(f"  Jacobian compiled + first call in {time.time() - t0:.1f} s")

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
                log(f"  integrating: t_sim={counter['t_max']:.3f}/{t_end:.1f} s, "
                    f"rhs calls={counter['n']}, {rate:.0f}/s")
                counter['t_last'] = now
        return rhs_raw(t, y)

    log(f"starting solve_ivp (method={method}, rtol={rtol:g}, atol={atol:g})...")
    t_eval = np.linspace(0.0, t_end, n_frames)
    t0 = time.time()
    sol = solve_ivp(
        rhs, (0.0, t_end), y0,
        method=method, jac=jac_raw, t_eval=t_eval,
        rtol=rtol, atol=atol,
    )
    log(f"  solve_ivp done in {time.time() - t0:.1f} s")
    log(f"  success={sol.success}  message={sol.message}")
    log(f"  steps={len(sol.t)}  nfev={sol.nfev}  njev={sol.njev}")
    return sol


def _build_figure(params: RobotParams, sol):
    n = params.n
    total_L = float(jnp.sum(params.L))

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 7), height_ratios=[3, 1])
    ax.set_aspect('equal')
    ax.set_xlim(-0.2 * total_L, 1.1 * total_L)
    ax.set_ylim(-0.6 * total_L, 0.6 * total_L)
    ax.grid(True, alpha=0.3)
    ax.set_title('Tendon-driven chain')

    chain_line, = ax.plot([], [], 'o-', lw=4, color='steelblue',
                          markersize=8, markerfacecolor='white', zorder=3)
    cable_L_line, = ax.plot([], [], '-', lw=1.5, color='crimson',
                            alpha=0.85, label='left cable')
    cable_R_line, = ax.plot([], [], '-', lw=1.5, color='seagreen',
                            alpha=0.85, label='right cable')
    ax.plot([0, total_L], [0, 0], '--', lw=0.8, color='gray', alpha=0.5)
    ax.legend(loc='lower right')
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                        verticalalignment='top', family='monospace')

    t_dense = np.linspace(sol.t[0], sol.t[-1], 400)
    T_L = np.asarray(tension_schedule_left(jnp.asarray(t_dense)))
    T_R = np.asarray(tension_schedule_right(jnp.asarray(t_dense)))
    ax2.plot(t_dense, T_L, color='crimson', label='T_L')
    ax2.plot(t_dense, T_R, color='seagreen', label='T_R')
    ax2.set_xlabel('time [s]')
    ax2.set_ylabel('tension [N]')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    cursor = ax2.axvline(sol.t[0], color='k', lw=0.8, alpha=0.5)

    def set_frame(i):
        theta = jnp.asarray(sol.y[:n, i])
        chain = np.asarray(chain_polyline(theta, params))
        cL = np.asarray(cable_polyline(theta, params.routing_left, params))
        cR = np.asarray(cable_polyline(theta, params.routing_right, params))
        chain_line.set_data(chain[:, 0], chain[:, 1])
        cable_L_line.set_data(cL[:, 0], cL[:, 1])
        cable_R_line.set_data(cR[:, 0], cR[:, 1])
        t = sol.t[i]
        tl = float(tension_schedule_left(jnp.asarray(t)))
        tr = float(tension_schedule_right(jnp.asarray(t)))
        time_text.set_text(f't = {t:5.2f} s\nT_L = {tl:4.2f} N\nT_R = {tr:4.2f} N')
        cursor.set_xdata([t, t])
        return chain_line, cable_L_line, cable_R_line, time_text, cursor

    return fig, set_frame


def save_snapshots(params: RobotParams, sol, prefix: str = 'snapshot') -> None:
    """Always-on artifact: save PNGs at t=0, mid, end so there's evidence
    of a run even if no GUI window can open."""
    n_frames = len(sol.t)
    picks = [0, n_frames // 2, n_frames - 1]
    for i in picks:
        fig, set_frame = _build_figure(params, sol)
        set_frame(i)
        fname = f'{prefix}_t{sol.t[i]:.2f}.png'.replace('.', '_', 1)
        path = os.path.join(SCRIPT_DIR, fname)
        fig.savefig(path, dpi=120, bbox_inches='tight')
        plt.close(fig)
        log(f"  saved {path}")


def show_or_save(params: RobotParams, sol, save_mp4: bool = False) -> None:
    backend = matplotlib.get_backend().lower()
    interactive = backend not in ('agg', 'pdf', 'svg', 'ps')
    log(f"matplotlib backend = {matplotlib.get_backend()} "
        f"(interactive={interactive})")

    save_snapshots(params, sol)

    if save_mp4 or not interactive:
        log("rendering animation to file (this can take a while)...")
        fig, set_frame = _build_figure(params, sol)
        anim = animation.FuncAnimation(
            fig, set_frame, frames=len(sol.t), interval=30, blit=False, repeat=False,
        )
        out = os.path.join(SCRIPT_DIR, 'simulation.mp4')
        try:
            anim.save(out, fps=30, dpi=120)
            log(f"  saved {out}")
        except Exception as exc:                       # ffmpeg missing, etc.
            log(f"  mp4 save failed ({exc}); falling back to GIF")
            out = os.path.join(SCRIPT_DIR, 'simulation.gif')
            anim.save(out, fps=30, writer='pillow')
            log(f"  saved {out}")
        plt.close(fig)
        return

    log("opening interactive matplotlib window (close it to exit)...")
    fig, set_frame = _build_figure(params, sol)
    anim = animation.FuncAnimation(
        fig, set_frame, frames=len(sol.t), interval=30, blit=False, repeat=True,
    )
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    save_mp4 = '--save' in sys.argv
    fast = '--fast' in sys.argv         # very loose tolerances for quick iteration
    use_diffrax = '--diffrax' in sys.argv
    use_scipy_jax = '--scipy-jax' in sys.argv
    method = (
        'LSODA' if '--lsoda' in sys.argv else
        'Radau' if '--radau' in sys.argv else
        'DOP853' if '--dop853' in sys.argv else
        'RK45'
    )

    log("=== tendon-driven chain simulation ===")
    params = params_from_config()
    log(f"  n={params.n}, total length={float(jnp.sum(params.L)):.3f} m")
    log(f"  link L  = {np.asarray(params.L)}")
    log(f"  link m  = {np.asarray(params.m)}")
    log(f"  k_spring = {np.asarray(params.k_spring)}")
    log(f"  e_cable  = {np.asarray(config.CABLE_ECCENTRICITY)}")

    tol_kwargs = dict(rtol=1e-2, atol=1e-4) if fast else {}
    if use_diffrax:
        sol = run_diffrax(params, **tol_kwargs)
    elif use_scipy_jax:
        sol = run_scipy(params, method=method, **tol_kwargs)
    else:
        sol = run_numpy(params, method=method, **tol_kwargs)

    if len(getattr(sol, 't', [])) == 0:
        log(f"ERROR: solver produced no steps. message={sol.message}")
        log("  try --radau (stiff implicit) or --dop853 (higher-order explicit)")
        sys.exit(1)

    show_or_save(params, sol, save_mp4=save_mp4)
    log("done.")
