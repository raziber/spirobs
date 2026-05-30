"""Planar tendon-driven chain: kinematics, mass matrix, cable, springs, limits.

Conventions
-----------
* Planar 2D, x-y plane. Base is fixed at the origin with zero orientation.
* `n` moving links indexed 0..n-1. Generalized coordinates are relative joint
  angles `theta = (theta_0, ..., theta_{n-1})` where theta_i is link i's angle
  relative to its parent (link i-1, or the world for i=0). Rest pose is
  theta = 0 (straight chain along +x).
* Each link i has length L_i, mass m_i, COM offset r_i along its axis, and
  inertia Iz_i about its own COM.
* Cable routing is an array of shape (M, 3). Each row is `(link_idx, s, e)`:
  `link_idx = -1` means the world/base frame (so `(s, e)` is `(x, y)` in
  world); `link_idx = k` (0 <= k < n) means link k's local frame, where `s`
  is along the link's long axis from its proximal joint and `e` is the
  perpendicular offset. The cable is a polyline through these points in order;
  the last row is the cable anchor. A typical tendon-driven finger places one
  guide per link plus an anchor on the tip, so M = n + 2.

All physics functions are pure and JAX-compatible so the cable torques and
Coriolis terms fall out of autodiff.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class RobotParams:
    n: int
    L: jnp.ndarray            # (n,) link lengths
    m: jnp.ndarray            # (n,) link masses
    r: jnp.ndarray            # (n,) COM offset along link from its proximal joint
    Iz: jnp.ndarray           # (n,) inertia about each link's own COM
    k_spring: jnp.ndarray     # (n,) torsional spring stiffness per joint
    theta_rest: jnp.ndarray   # (n,) spring rest angle (usually zeros)
    theta_min: jnp.ndarray    # (n,) lower hard-stop angle
    theta_max: jnp.ndarray    # (n,) upper hard-stop angle
    damping_alpha: float      # Rayleigh damping, D = alpha * diag(k_spring)
    k_stop: jnp.ndarray       # (n,) per-joint hard-stop penalty stiffness
    routing_left: jnp.ndarray   # (M, 3) cable-L routing points (link_idx, s, e)
    routing_right: jnp.ndarray  # (M, 3) cable-R routing points (link_idx, s, e)


# ---------- forward kinematics ----------

def link_frames(theta: jnp.ndarray, params: RobotParams):
    """Return (ox, oy, phi): per-link proximal-joint position and absolute angle.

    `phi[i]` is link i's orientation in the world; `(ox[i], oy[i])` is the
    world position of its proximal joint.
    """
    phi = jnp.cumsum(theta)
    dx = params.L * jnp.cos(phi)
    dy = params.L * jnp.sin(phi)
    ox = jnp.concatenate([jnp.zeros(1), jnp.cumsum(dx)[:-1]])
    oy = jnp.concatenate([jnp.zeros(1), jnp.cumsum(dy)[:-1]])
    return ox, oy, phi


def link_coms(theta: jnp.ndarray, params: RobotParams):
    ox, oy, phi = link_frames(theta, params)
    return ox + params.r * jnp.cos(phi), oy + params.r * jnp.sin(phi)


def chain_polyline(theta: jnp.ndarray, params: RobotParams):
    """(n+1, 2) world coords of the chain: each joint + the distal tip."""
    ox, oy, phi = link_frames(theta, params)
    tip_x = ox[-1] + params.L[-1] * jnp.cos(phi[-1])
    tip_y = oy[-1] + params.L[-1] * jnp.sin(phi[-1])
    return jnp.stack([
        jnp.concatenate([ox, tip_x[None]]),
        jnp.concatenate([oy, tip_y[None]]),
    ], axis=1)


# ---------- cable ----------

def cable_polyline(theta: jnp.ndarray, routing: jnp.ndarray, params: RobotParams):
    """(M, 2) world coords of cable routing points along the chain.

    `routing` has rows (link_idx, s, e). We pad the per-link frames with an
    identity world frame at index 0 and shift link_idx by +1 so that
    link_idx = -1 (world) lands on the padded slot.
    """
    ox, oy, phi = link_frames(theta, params)
    ox_pad = jnp.concatenate([jnp.zeros(1), ox])
    oy_pad = jnp.concatenate([jnp.zeros(1), oy])
    phi_pad = jnp.concatenate([jnp.zeros(1), phi])

    idx = (routing[:, 0] + 1).astype(jnp.int32)
    s = routing[:, 1]
    e = routing[:, 2]
    cphi = jnp.cos(phi_pad[idx])
    sphi = jnp.sin(phi_pad[idx])
    px = ox_pad[idx] + s * cphi - e * sphi
    py = oy_pad[idx] + s * sphi + e * cphi
    return jnp.stack([px, py], axis=1)


def cable_length(theta: jnp.ndarray, routing: jnp.ndarray, params: RobotParams):
    pts = cable_polyline(theta, routing, params)
    return jnp.sum(jnp.linalg.norm(jnp.diff(pts, axis=0), axis=1))


# ---------- mass matrix and Coriolis ----------

def mass_matrix(theta: jnp.ndarray, params: RobotParams):
    """Configuration-dependent mass matrix M(theta), symmetric PSD.

    The translational COM Jacobian is computed analytically (rotation by 90° of
    the vector from joint j's pivot to link k's COM) rather than via
    `jax.jacfwd`. This keeps the compiled graph linear in n inside this
    function, so that the outer `jacfwd` in `coriolis_bias` only adds one layer
    of AD instead of being a nested pair (which blows up at large n).
    """
    n = params.n
    cx, cy = link_coms(theta, params)
    ox, oy, _ = link_frames(theta, params)
    mask = jnp.tri(n)                              # mask[k, j] = 1 if j <= k
    Jx = -(cy[:, None] - oy[None, :]) * mask       # (n, n): dcx_k / dtheta_j
    Jy = (cx[:, None] - ox[None, :]) * mask        # (n, n): dcy_k / dtheta_j
    Jphi = mask                                    # dphi_k / dtheta_j
    M = (Jx.T * params.m) @ Jx + (Jy.T * params.m) @ Jy + (Jphi.T * params.Iz) @ Jphi
    return M


def coriolis_bias(theta: jnp.ndarray, thetadot: jnp.ndarray, params: RobotParams):
    """h(theta, thetadot) = (dM/dt) thetadot - d/dtheta (1/2 thetadot^T M thetadot)."""
    dM = jax.jacfwd(lambda th: mass_matrix(th, params))(theta)   # (n,n,n): dM[i,j,k]=dM_ij/dtheta_k
    term1 = jnp.einsum('ijk,j,k->i', dM, thetadot, thetadot)
    term2 = 0.5 * jnp.einsum('jki,j,k->i', dM, thetadot, thetadot)
    return term1 - term2


# ---------- rhs builder ----------

def make_rhs(
    params: RobotParams,
    tension_left: Callable[[float], float],
    tension_right: Callable[[float], float],
):
    """Return (rhs_fn(t, y) -> dy/dt, jac_fn(t, y) -> d(rhs)/dy), both numpy-out.

    State y = concat(theta, thetadot), length 2n.
    """
    n = params.n
    grad_L_left = jax.grad(lambda th: cable_length(th, params.routing_left, params))
    grad_L_right = jax.grad(lambda th: cable_length(th, params.routing_right, params))

    def joint_limit_torque(theta):
        over = jnp.maximum(theta - params.theta_max, 0.0)
        under = jnp.minimum(theta - params.theta_min, 0.0)
        return -params.k_stop * (over + under)

    def rhs_jax(t, y):
        theta, thetadot = y[:n], y[n:]
        T_L = tension_left(t)
        T_R = tension_right(t)

        M = mass_matrix(theta, params)
        h = coriolis_bias(theta, thetadot, params)

        tau = (
            -params.k_spring * (theta - params.theta_rest)        # spring
            - params.damping_alpha * params.k_spring * thetadot   # Rayleigh damping
            + joint_limit_torque(theta)                           # hard stops
            - T_L * grad_L_left(theta)                            # left cable
            - T_R * grad_L_right(theta)                           # right cable
            - h                                                   # Coriolis/centrifugal bias
        )
        thetaddot = jnp.linalg.solve(M, tau)
        return jnp.concatenate([thetadot, thetaddot])

    rhs_jit = jax.jit(rhs_jax)
    jac_jit = jax.jit(jax.jacfwd(rhs_jax, argnums=1))

    def rhs_np(t, y):
        return np.asarray(rhs_jit(float(t), jnp.asarray(y)))

    def jac_np(t, y):
        return np.asarray(jac_jit(float(t), jnp.asarray(y)))

    return rhs_np, jac_np


def make_rhs_jax(
    params: RobotParams,
    tension_left: Callable[[float], float],
    tension_right: Callable[[float], float],
    limit_smoothing: float = 1e-2,
    include_coriolis: bool = True,
):
    """Pure-JAX rhs(t, y, args) for diffrax. No numpy round-tripping.

    `limit_smoothing` (radians) replaces the non-smooth max(.,0) joint-limit
    penalty with a C^infinity approximation 0.5*(x + sqrt(x^2 + delta^2)).
    Without it, the implicit ODE solver's Newton iterations bog down on the
    derivative discontinuity at the limits.

    `include_coriolis=False` drops the centripetal/Coriolis bias term. That
    term requires `jacfwd(mass_matrix)`, producing an O(n^3) compile graph
    that makes XLA compilation explode at large n. For a heavily damped,
    slow-moving tendon chain, the Coriolis contribution is negligible.
    """
    n = params.n
    grad_L_left = jax.grad(lambda th: cable_length(th, params.routing_left, params))
    grad_L_right = jax.grad(lambda th: cable_length(th, params.routing_right, params))

    delta = limit_smoothing

    def smooth_max(x):
        return 0.5 * (x + jnp.sqrt(x * x + delta * delta))

    def rhs(t, y, args):
        theta, thetadot = y[:n], y[n:]
        T_L = tension_left(t)
        T_R = tension_right(t)

        M = mass_matrix(theta, params)

        over = smooth_max(theta - params.theta_max)
        under = -smooth_max(-(theta - params.theta_min))
        tau_limit = -params.k_stop * (over + under)

        tau = (
            -params.k_spring * (theta - params.theta_rest)
            - params.damping_alpha * params.k_spring * thetadot
            + tau_limit
            - T_L * grad_L_left(theta)
            - T_R * grad_L_right(theta)
        )
        if include_coriolis:
            tau = tau - coriolis_bias(theta, thetadot, params)

        thetaddot = jnp.linalg.solve(M, tau)
        return jnp.concatenate([thetadot, thetaddot])

    return rhs


# ---------- pure-numpy rhs (no JAX, no JIT) ----------

def _cable_torque_np(theta, T, routing, ox, oy, cphi, sphi):
    """Analytic cable torque in pure numpy.

    Each routing point's world position has Jacobian wrt theta_i equal to a
    90-deg rotation of (point - joint_i_pivot) if i is upstream of the
    routing point's link, else zero. Cable-length gradient follows from the
    chain rule over segments, dotted with the segment unit vector.
    """
    n = len(theta)
    link_idx = routing[:, 0].astype(np.int64)
    s_off = routing[:, 1]
    e_off = routing[:, 2]

    ox_pad = np.concatenate([[0.0], ox])
    oy_pad = np.concatenate([[0.0], oy])
    cphi_pad = np.concatenate([[1.0], cphi])
    sphi_pad = np.concatenate([[0.0], sphi])

    idx = link_idx + 1
    cphi_j = cphi_pad[idx]
    sphi_j = sphi_pad[idx]
    px = ox_pad[idx] + s_off * cphi_j - e_off * sphi_j
    py = oy_pad[idx] + s_off * sphi_j + e_off * cphi_j

    vx = np.diff(px)
    vy = np.diff(py)
    seg_len = np.sqrt(vx * vx + vy * vy) + 1e-12
    ux = vx / seg_len
    uy = vy / seg_len

    joint_indices = np.arange(n)
    mask = (link_idx[:, None] >= joint_indices[None, :]) & (link_idx[:, None] >= 0)
    Jpx = np.where(mask, -(py[:, None] - oy[None, :]), 0.0)
    Jpy = np.where(mask, (px[:, None] - ox[None, :]), 0.0)
    Jvx = np.diff(Jpx, axis=0)
    Jvy = np.diff(Jpy, axis=0)

    dL_dtheta = ux @ Jvx + uy @ Jvy
    return -T * dL_dtheta


def make_static_residual_np(
    params: RobotParams,
    tension_left: Callable[[float], float],
    tension_right: Callable[[float], float],
    limit_smoothing: float = 1e-2,
):
    """Static torque residual r(theta, t). Zero == equilibrium pose.

    For a heavily overdamped chain (per-joint damping ratio >> 1) the inertia
    term is irrelevant on the timescale of the tension schedule: at each t,
    theta(t) is just the root of `K theta + tau_limit + tau_cable = 0`. This
    is what `run_static` solves instead of integrating an ODE.
    """
    n = params.n
    delta = limit_smoothing
    L = np.asarray(params.L)
    k_spring = np.asarray(params.k_spring)
    theta_rest = np.asarray(params.theta_rest)
    theta_min = np.asarray(params.theta_min)
    theta_max = np.asarray(params.theta_max)
    k_stop = np.asarray(params.k_stop)
    routing_L = np.asarray(params.routing_left)
    routing_R = np.asarray(params.routing_right)

    def smooth_max(x):
        return 0.5 * (x + np.sqrt(x * x + delta * delta))

    def residual(theta, t):
        T_L = float(tension_left(t))
        T_R = float(tension_right(t))

        phi = np.cumsum(theta)
        cphi = np.cos(phi)
        sphi = np.sin(phi)
        dx = L * cphi
        dy = L * sphi
        ox = np.empty(n)
        oy = np.empty(n)
        ox[0] = 0.0
        oy[0] = 0.0
        if n > 1:
            ox[1:] = np.cumsum(dx)[:-1]
            oy[1:] = np.cumsum(dy)[:-1]

        over = smooth_max(theta - theta_max)
        under = -smooth_max(-(theta - theta_min))
        tau_limit = -k_stop * (over + under)
        tau_spring = -k_spring * (theta - theta_rest)
        tau_cable_L = _cable_torque_np(theta, T_L, routing_L, ox, oy, cphi, sphi)
        tau_cable_R = _cable_torque_np(theta, T_R, routing_R, ox, oy, cphi, sphi)
        return tau_spring + tau_limit + tau_cable_L + tau_cable_R

    return residual


def make_rhs_np(
    params: RobotParams,
    tension_left: Callable[[float], float],
    tension_right: Callable[[float], float],
    limit_smoothing: float = 1e-2,
):
    """Pure-numpy rhs(t, y) for scipy.integrate.solve_ivp. No JAX, no compile.

    Hand-coded forward kinematics, mass matrix (via analytic COM Jacobians),
    and cable torques. For chains of tens of links this beats the JAX path
    end-to-end because there's zero compile step and per-call overhead is
    ~10 us instead of ~150 us.
    """
    n = params.n
    delta = limit_smoothing
    L = np.asarray(params.L)
    m = np.asarray(params.m)
    r = np.asarray(params.r)
    Iz = np.asarray(params.Iz)
    k_spring = np.asarray(params.k_spring)
    theta_rest = np.asarray(params.theta_rest)
    theta_min = np.asarray(params.theta_min)
    theta_max = np.asarray(params.theta_max)
    k_stop = np.asarray(params.k_stop)
    damping_alpha = float(params.damping_alpha)
    routing_L = np.asarray(params.routing_left)
    routing_R = np.asarray(params.routing_right)
    tri = np.tri(n)

    def smooth_max(x):
        return 0.5 * (x + np.sqrt(x * x + delta * delta))

    def rhs(t, y):
        theta = y[:n]
        thetadot = y[n:]
        T_L = float(tension_left(t))
        T_R = float(tension_right(t))

        phi = np.cumsum(theta)
        cphi = np.cos(phi)
        sphi = np.sin(phi)
        dx = L * cphi
        dy = L * sphi
        ox = np.empty(n)
        oy = np.empty(n)
        ox[0] = 0.0
        oy[0] = 0.0
        if n > 1:
            ox[1:] = np.cumsum(dx)[:-1]
            oy[1:] = np.cumsum(dy)[:-1]
        cx = ox + r * cphi
        cy = oy + r * sphi

        Jx = -(cy[:, None] - oy[None, :]) * tri
        Jy = (cx[:, None] - ox[None, :]) * tri
        M = (Jx.T * m) @ Jx + (Jy.T * m) @ Jy + (tri.T * Iz) @ tri

        over = smooth_max(theta - theta_max)
        under = -smooth_max(-(theta - theta_min))
        tau_limit = -k_stop * (over + under)
        tau_spring = -k_spring * (theta - theta_rest)
        tau_damp = -damping_alpha * k_spring * thetadot
        tau_cable_L = _cable_torque_np(theta, T_L, routing_L, ox, oy, cphi, sphi)
        tau_cable_R = _cable_torque_np(theta, T_R, routing_R, ox, oy, cphi, sphi)

        tau = tau_spring + tau_damp + tau_limit + tau_cable_L + tau_cable_R
        thetaddot = np.linalg.solve(M, tau)
        return np.concatenate([thetadot, thetaddot])

    return rhs
