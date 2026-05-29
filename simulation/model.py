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
    k_stop: float             # hard-stop penalty stiffness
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
    """Configuration-dependent mass matrix M(theta), symmetric PSD."""
    cx = lambda th: link_coms(th, params)[0]
    cy = lambda th: link_coms(th, params)[1]
    Jx = jax.jacfwd(cx)(theta)                 # (n, n)
    Jy = jax.jacfwd(cy)(theta)
    # phi_i = sum_{j<=i} theta_j, so d phi_i / d theta_j = 1 if j <= i else 0
    Jphi = jnp.tril(jnp.ones((params.n, params.n)))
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
):
    """Pure-JAX rhs(t, y, args) for diffrax. No numpy round-tripping.

    `limit_smoothing` (radians) replaces the non-smooth max(.,0) joint-limit
    penalty with a C^infinity approximation 0.5*(x + sqrt(x^2 + delta^2)).
    Without it, the implicit ODE solver's Newton iterations bog down on the
    derivative discontinuity at the limits.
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
        h = coriolis_bias(theta, thetadot, params)

        # Smooth one-sided penalties: ~0 well below limit, linear well past it,
        # with a width-delta quadratic blend through the corner.
        over = smooth_max(theta - params.theta_max)
        under = -smooth_max(-(theta - params.theta_min))
        tau_limit = -params.k_stop * (over + under)

        tau = (
            -params.k_spring * (theta - params.theta_rest)
            - params.damping_alpha * params.k_spring * thetadot
            + tau_limit
            - T_L * grad_L_left(theta)
            - T_R * grad_L_right(theta)
            - h
        )
        thetaddot = jnp.linalg.solve(M, tau)
        return jnp.concatenate([thetadot, thetaddot])

    return rhs
