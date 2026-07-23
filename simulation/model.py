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

All physics functions are pure and JAX-compatible. Cable torques are assembled
from segment Jacobians so each segment can carry a different friction-attenuated
tension.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - optional acceleration dependency
    njit = None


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
    cable_link_mu: float      # capstan friction coefficient at cable/linkage guides
    cable_friction_velocity_scale: float = 1e-3  # m/s, smooth direction reversal


@dataclass(frozen=True)
class CylinderObjectParams:
    radius: float
    mass: float
    table_mu: float
    gravity: float
    friction_speed_smoothing: float
    initial_position: np.ndarray
    initial_velocity: np.ndarray


@dataclass(frozen=True)
class LinkContactParams:
    local_vertices: np.ndarray  # (n, P, 2), per-link polygon in local coords
    stiffness: float
    damping: float
    link_mu: float


@dataclass(frozen=True)
class SelfContactParams:
    local_vertices: np.ndarray  # (n, P, 2), convex per-link polygons
    stiffness: float
    damping: float
    friction_mu: float
    speed_smoothing: float
    axis_smoothing: float
    support_smoothing: float
    min_link_separation: int = 2  # skip directly connected neighbors


def _self_contact_pairs(n: int, min_link_separation: int) -> np.ndarray:
    return np.asarray(
        [(i, j) for i in range(n) for j in range(i + min_link_separation, n)],
        dtype=np.int32,
    ).reshape(-1, 2)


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


def cable_length_rate(
    theta: jnp.ndarray,
    thetadot: jnp.ndarray,
    routing: jnp.ndarray,
    params: RobotParams,
):
    """Cable path-length rate; positive is pay-out from base toward the tip."""
    return jax.jvp(
        lambda th: cable_length(th, routing, params),
        (theta,),
        (thetadot,),
    )[1]


def cable_segment_tensions(
    theta: jnp.ndarray,
    thetadot: jnp.ndarray,
    T: float,
    routing: jnp.ndarray,
    params: RobotParams,
):
    """Return segment tensions for the direction-aware kinetic capstan model.

    `T` is the commanded motor-side tension at segment 0. At each interior
    guide, tension is multiplied by `exp(gamma * mu * wrap_angle)`, where
    `gamma = tanh(L_dot / velocity_scale)`. Thus pay-out toward the tip raises
    downstream tension, reel-in toward the base lowers it, and the transition
    is smooth near zero speed for numerical stability.
    """
    pts = cable_polyline(theta, routing, params)
    seg = jnp.diff(pts, axis=0)
    seg_len = jnp.linalg.norm(seg, axis=1) + 1e-12
    unit = seg / seg_len[:, None]
    dot = jnp.sum(unit[:-1] * unit[1:], axis=1)
    wrap_angles = jnp.arccos(jnp.clip(dot, -1.0, 1.0))
    guide_mask = routing[1:-1, 0] >= 0.0
    gamma = jnp.tanh(
        cable_length_rate(theta, thetadot, routing, params)
        / params.cable_friction_velocity_scale
    )
    factors_at_guides = jnp.where(
        guide_mask,
        jnp.exp(gamma * params.cable_link_mu * wrap_angles),
        1.0,
    )
    factors = jnp.concatenate([jnp.ones(1), jnp.cumprod(factors_at_guides)])
    return T * factors


def cable_torque_jax(
    theta: jnp.ndarray,
    thetadot: jnp.ndarray,
    T: float,
    routing: jnp.ndarray,
    params: RobotParams,
):
    """Generalized cable torque with per-segment capstan tension losses."""
    n = params.n
    link_idx = routing[:, 0].astype(jnp.int32)
    pts = cable_polyline(theta, routing, params)
    px = pts[:, 0]
    py = pts[:, 1]

    seg = jnp.diff(pts, axis=0)
    seg_len = jnp.linalg.norm(seg, axis=1) + 1e-12
    unit = seg / seg_len[:, None]
    tensions = cable_segment_tensions(theta, thetadot, T, routing, params)

    ox, oy, _ = link_frames(theta, params)
    joint_indices = jnp.arange(n)
    mask = (link_idx[:, None] >= joint_indices[None, :]) & (link_idx[:, None] >= 0)
    Jpx = jnp.where(mask, -(py[:, None] - oy[None, :]), 0.0)
    Jpy = jnp.where(mask, (px[:, None] - ox[None, :]), 0.0)
    Jvx = jnp.diff(Jpx, axis=0)
    Jvy = jnp.diff(Jpy, axis=0)

    dL_dtheta = (tensions * unit[:, 0]) @ Jvx + (tensions * unit[:, 1]) @ Jvy
    return -dL_dtheta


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
    self_contact: SelfContactParams | None = None,
):
    """Return (rhs_fn(t, y) -> dy/dt, jac_fn(t, y) -> d(rhs)/dy), both numpy-out.

    State y = concat(theta, thetadot), length 2n.
    """
    n = params.n
    self_pairs = _self_contact_pairs(
        n, self_contact.min_link_separation if self_contact is not None else n + 1
    )
    has_self_contact = self_contact is not None and len(self_pairs) > 0
    self_vertices = jnp.asarray(self_contact.local_vertices) if self_contact is not None else None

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
            + cable_torque_jax(theta, thetadot, T_L, params.routing_left, params)
            + cable_torque_jax(theta, thetadot, T_R, params.routing_right, params)
            - h                                                   # Coriolis/centrifugal bias
        )
        if has_self_contact:
            ox, oy, phi = link_frames(theta, params)
            tau_self, _ = _self_contact_forces_jax(
                theta, thetadot, ox, oy, jnp.cos(phi), jnp.sin(phi),
                self_vertices, jnp.asarray(self_pairs), self_contact.stiffness,
                self_contact.damping, self_contact.friction_mu,
                self_contact.speed_smoothing, self_contact.axis_smoothing,
                self_contact.support_smoothing,
            )
            tau = tau + tau_self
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
    self_contact: SelfContactParams | None = None,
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
    self_pairs = _self_contact_pairs(
        n, self_contact.min_link_separation if self_contact is not None else n + 1
    )
    has_self_contact = self_contact is not None and len(self_pairs) > 0
    self_vertices = jnp.asarray(self_contact.local_vertices) if self_contact is not None else None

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
            + cable_torque_jax(theta, thetadot, T_L, params.routing_left, params)
            + cable_torque_jax(theta, thetadot, T_R, params.routing_right, params)
        )
        if include_coriolis:
            tau = tau - coriolis_bias(theta, thetadot, params)

        if has_self_contact:
            ox, oy, phi = link_frames(theta, params)
            tau_self, _ = _self_contact_forces_jax(
                theta, thetadot, ox, oy, jnp.cos(phi), jnp.sin(phi),
                self_vertices, jnp.asarray(self_pairs), self_contact.stiffness,
                self_contact.damping, self_contact.friction_mu,
                self_contact.speed_smoothing, self_contact.axis_smoothing,
                self_contact.support_smoothing,
            )
            tau = tau + tau_self

        thetaddot = jnp.linalg.solve(M, tau)
        return jnp.concatenate([thetadot, thetaddot])

    return rhs


def _point_in_polygon_jax(point: jnp.ndarray, polygon: jnp.ndarray) -> jnp.ndarray:
    x, y = point[0], point[1]
    xs = polygon[:, 0]
    ys = polygon[:, 1]
    xs_prev = jnp.roll(xs, 1)
    ys_prev = jnp.roll(ys, 1)
    intersects = (ys > y) != (ys_prev > y)
    x_cross = (xs_prev - xs) * (y - ys) / (ys_prev - ys + 1e-15) + xs
    crossings = jnp.sum(intersects & (x < x_cross))
    return (crossings % 2) == 1


def _closest_segment_contact_jax(point: jnp.ndarray, polygon: jnp.ndarray):
    starts = polygon
    ends = jnp.roll(polygon, -1, axis=0)
    edges = ends - starts
    edge_len2 = jnp.sum(edges * edges, axis=1) + 1e-15
    edge_t = jnp.clip(jnp.sum((point[None, :] - starts) * edges, axis=1) / edge_len2, 0.0, 1.0)
    closest = starts + edge_t[:, None] * edges
    delta = point[None, :] - closest
    dist2 = jnp.sum(delta * delta, axis=1)
    edge_idx = jnp.argmin(dist2)
    return closest[edge_idx], jnp.sqrt(dist2[edge_idx]), edge_idx, edge_t[edge_idx]


def _link_contact_forces_jax(
    theta: jnp.ndarray,
    thetadot: jnp.ndarray,
    obj_pos: jnp.ndarray,
    obj_vel: jnp.ndarray,
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    cphi: jnp.ndarray,
    sphi: jnp.ndarray,
    local_vertices: jnp.ndarray,
    stiffness: float,
    damping: float,
    link_mu: float,
    radius: float,
    speed_smoothing: float,
):
    """JAX equivalent of `_link_contact_forces_np`, vectorized over links."""
    n = theta.shape[0]
    joint_indices = jnp.arange(n)

    def per_link(link_i, local):
        s = local[:, 0]
        e = local[:, 1]
        polygon = jnp.stack([
            ox[link_i] + s * cphi[link_i] - e * sphi[link_i],
            oy[link_i] + s * sphi[link_i] + e * cphi[link_i],
        ], axis=1)

        boundary_point, dist, edge_idx, edge_t = _closest_segment_contact_jax(obj_pos, polygon)
        inside = _point_in_polygon_jax(obj_pos, polygon)
        active = inside | (dist < radius)

        edge_start = polygon[edge_idx]
        edge_end = polygon[(edge_idx + 1) % polygon.shape[0]]
        edge = edge_end - edge_start
        signed_area = 0.5 * jnp.sum(
            polygon[:, 0] * jnp.roll(polygon[:, 1], -1)
            - jnp.roll(polygon[:, 0], -1) * polygon[:, 1]
        )
        normal_inside = jnp.where(
            signed_area >= 0.0,
            jnp.array([edge[1], -edge[0]]),
            jnp.array([-edge[1], edge[0]]),
        )
        inside_norm = jnp.linalg.norm(normal_inside)
        normal_inside = normal_inside / jnp.maximum(inside_norm, 1e-12)
        active = active & ((~inside) | (inside_norm >= 1e-12))

        normal_outside = (obj_pos - boundary_point) / jnp.maximum(dist, 1e-12)
        normal = jnp.where(inside, normal_inside, normal_outside)
        penetration = jnp.where(inside, radius + dist, radius - dist)

        local_a = local[edge_idx]
        local_b = local[(edge_idx + 1) % polygon.shape[0]]
        local_contact = local_a + edge_t * (local_b - local_a)
        s_c, e_c = local_contact[0], local_contact[1]
        contact_point = jnp.array([
            ox[link_i] + s_c * cphi[link_i] - e_c * sphi[link_i],
            oy[link_i] + s_c * sphi[link_i] + e_c * cphi[link_i],
        ])

        upstream = joint_indices <= link_i
        Jx = jnp.where(upstream, -(contact_point[1] - oy), 0.0)
        Jy = jnp.where(upstream, contact_point[0] - ox, 0.0)
        link_vel = jnp.array([Jx @ thetadot, Jy @ thetadot])
        rel_vel = obj_vel - link_vel
        vn = rel_vel @ normal

        normal_force_mag = stiffness * penetration - damping * jnp.minimum(vn, 0.0)
        normal_force_mag = jnp.maximum(normal_force_mag, 0.0)
        normal_force_mag = jnp.where(active, normal_force_mag, 0.0)
        force = normal_force_mag * normal

        tangent_vel = rel_vel - vn * normal
        tangent_speed = jnp.linalg.norm(tangent_vel)
        friction_force = (
            -link_mu
            * normal_force_mag
            * tangent_vel
            / jnp.sqrt(tangent_speed * tangent_speed + speed_smoothing * speed_smoothing)
        )
        force = force + jnp.where((tangent_speed > 0.0) & (link_mu > 0.0), friction_force, 0.0)

        link_force = -force
        tau = Jx * link_force[0] + Jy * link_force[1]
        return tau, force

    taus, forces = jax.vmap(per_link)(jnp.arange(n), local_vertices)
    return jnp.sum(taus, axis=0), jnp.sum(forces, axis=0)


def _convex_polygon_contact_jax(
    poly_a: jnp.ndarray,
    poly_b: jnp.ndarray,
    axis_smoothing: float = 1e-6,
    support_smoothing: float = 1e-6,
):
    """SAT contact for two convex polygons: active, depth, A-to-B normal, point."""
    edges = jnp.concatenate([
        jnp.roll(poly_a, -1, axis=0) - poly_a,
        jnp.roll(poly_b, -1, axis=0) - poly_b,
    ])
    axes = jnp.stack([-edges[:, 1], edges[:, 0]], axis=1)
    axes = axes / jnp.maximum(jnp.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    proj_a = poly_a @ axes.T
    proj_b = poly_b @ axes.T
    min_a, max_a = jnp.min(proj_a, axis=0), jnp.max(proj_a, axis=0)
    min_b, max_b = jnp.min(proj_b, axis=0), jnp.max(proj_b, axis=0)
    move_positive = max_a - min_b
    move_negative = max_b - min_a
    overlaps = jnp.minimum(move_positive, move_negative)
    directions = jnp.where(move_positive <= move_negative, 1.0, -1.0)
    axis_idx = jnp.argmin(overlaps)
    depth = overlaps[axis_idx]
    candidate_normals = directions[:, None] * axes
    axis_weights = jnp.exp(-(overlaps - depth) / axis_smoothing)
    normal = jnp.sum(axis_weights[:, None] * candidate_normals, axis=0)
    normal = normal / jnp.maximum(jnp.linalg.norm(normal), 1e-12)
    support_a = poly_a @ normal
    support_b = poly_b @ normal
    weights_a = jax.nn.softmax((support_a - jnp.max(support_a)) / support_smoothing)
    weights_b = jax.nn.softmax((jnp.min(support_b) - support_b) / support_smoothing)
    point_a = jnp.sum(poly_a * weights_a[:, None], axis=0)
    point_b = jnp.sum(poly_b * weights_b[:, None], axis=0)
    return depth > 0.0, jnp.maximum(depth, 0.0), normal, 0.5 * (point_a + point_b)


def _self_contact_forces_jax(
    theta: jnp.ndarray,
    thetadot: jnp.ndarray,
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    cphi: jnp.ndarray,
    sphi: jnp.ndarray,
    local_vertices: jnp.ndarray,
    pairs: jnp.ndarray,
    stiffness: float,
    damping: float,
    friction_mu: float,
    speed_smoothing: float,
    axis_smoothing: float,
    support_smoothing: float,
):
    """Generalized forces from non-neighboring convex link-polygon contacts."""
    n = theta.shape[0]
    s = local_vertices[:, :, 0]
    e = local_vertices[:, :, 1]
    polygons = jnp.stack([
        ox[:, None] + s * cphi[:, None] - e * sphi[:, None],
        oy[:, None] + s * sphi[:, None] + e * cphi[:, None],
    ], axis=2)
    joint_indices = jnp.arange(n)

    def per_pair(pair):
        link_a, link_b = pair[0], pair[1]
        active, depth, normal, point = _convex_polygon_contact_jax(
            polygons[link_a], polygons[link_b], axis_smoothing, support_smoothing,
        )
        upstream_a = joint_indices <= link_a
        upstream_b = joint_indices <= link_b
        Jax = jnp.where(upstream_a, -(point[1] - oy), 0.0)
        Jay = jnp.where(upstream_a, point[0] - ox, 0.0)
        Jbx = jnp.where(upstream_b, -(point[1] - oy), 0.0)
        Jby = jnp.where(upstream_b, point[0] - ox, 0.0)
        vel_a = jnp.array([Jax @ thetadot, Jay @ thetadot])
        vel_b = jnp.array([Jbx @ thetadot, Jby @ thetadot])
        rel_vel = vel_b - vel_a
        vn = rel_vel @ normal
        normal_force = jnp.maximum(stiffness * depth - damping * jnp.minimum(vn, 0.0), 0.0)
        normal_force = jnp.where(active, normal_force, 0.0)
        tangent_vel = rel_vel - vn * normal
        tangent_speed = jnp.linalg.norm(tangent_vel)
        force_b = normal_force * normal
        force_b = force_b - (
            friction_mu * normal_force * tangent_vel
            / jnp.sqrt(tangent_speed * tangent_speed + speed_smoothing * speed_smoothing)
        )
        tau = (
            Jbx * force_b[0] + Jby * force_b[1]
            - Jax * force_b[0] - Jay * force_b[1]
        )
        return tau, jnp.where(active, depth, 0.0)

    taus, depths = jax.vmap(per_pair)(pairs)
    return jnp.sum(taus, axis=0), jnp.max(depths)


def _table_friction_force_jax(
    velocity: jnp.ndarray,
    mass: float,
    mu: float,
    gravity: float,
    speed_smoothing: float,
):
    speed = jnp.linalg.norm(velocity)
    force = -mu * mass * gravity * velocity / jnp.sqrt(speed * speed + speed_smoothing * speed_smoothing)
    return jnp.where((speed > 0.0) & (mu > 0.0), force, jnp.zeros(2))


def make_rhs_jax_contact(
    params: RobotParams,
    tension_left: Callable[[float], float],
    tension_right: Callable[[float], float],
    object_params: CylinderObjectParams | None,
    link_contact: LinkContactParams | None,
    self_contact: SelfContactParams | None = None,
    limit_smoothing: float = 1e-2,
    include_coriolis: bool = True,
):
    """Pure-JAX RHS for the full robot + object/contact state.

    This mirrors `make_rhs_np` but keeps the complete RHS inside JAX so the
    integrator can avoid Python callbacks during contact-heavy runs.
    """
    n = params.n
    delta = limit_smoothing
    has_object = object_params is not None
    has_link_contact = link_contact is not None
    self_pairs = _self_contact_pairs(
        n, self_contact.min_link_separation if self_contact is not None else n + 1
    )
    has_self_contact = self_contact is not None and len(self_pairs) > 0
    self_vertices = jnp.asarray(self_contact.local_vertices) if self_contact is not None else None
    local_vertices = (
        jnp.asarray(link_contact.local_vertices)
        if link_contact is not None
        else jnp.zeros((n, 1, 2))
    )

    if object_params is None:
        object_mass = 1.0
        object_radius = 0.0
        table_mu = 0.0
        gravity = 0.0
        friction_speed_smoothing = 1.0
    else:
        object_mass = float(object_params.mass)
        object_radius = float(object_params.radius)
        table_mu = float(object_params.table_mu)
        gravity = float(object_params.gravity)
        friction_speed_smoothing = float(object_params.friction_speed_smoothing)

    if link_contact is None:
        contact_stiffness = 0.0
        contact_damping = 0.0
        link_mu = 0.0
    else:
        contact_stiffness = float(link_contact.stiffness)
        contact_damping = float(link_contact.damping)
        link_mu = float(link_contact.link_mu)

    def smooth_max(x):
        return 0.5 * (x + jnp.sqrt(x * x + delta * delta))

    def rhs(t, y, args=None):
        theta = y[:n]
        thetadot = y[n:2 * n]
        T_L = tension_left(t)
        T_R = tension_right(t)

        ox, oy, phi = link_frames(theta, params)
        cphi = jnp.cos(phi)
        sphi = jnp.sin(phi)
        M = mass_matrix(theta, params)

        over = smooth_max(theta - params.theta_max)
        under = -smooth_max(-(theta - params.theta_min))
        tau_limit = -params.k_stop * (over + under)
        tau = (
            -params.k_spring * (theta - params.theta_rest)
            - params.damping_alpha * params.k_spring * thetadot
            + tau_limit
            + cable_torque_jax(theta, thetadot, T_L, params.routing_left, params)
            + cable_torque_jax(theta, thetadot, T_R, params.routing_right, params)
        )
        if include_coriolis:
            tau = tau - coriolis_bias(theta, thetadot, params)

        if has_self_contact:
            tau_self, _ = _self_contact_forces_jax(
                theta, thetadot, ox, oy, cphi, sphi,
                self_vertices, jnp.asarray(self_pairs), self_contact.stiffness,
                self_contact.damping, self_contact.friction_mu,
                self_contact.speed_smoothing, self_contact.axis_smoothing,
                self_contact.support_smoothing,
            )
            tau = tau + tau_self

        object_derivative = jnp.empty((0,), dtype=y.dtype)
        if has_object:
            obj_pos = y[2 * n:2 * n + 2]
            obj_vel = y[2 * n + 2:2 * n + 4]
            force_obj = _table_friction_force_jax(
                obj_vel,
                object_mass,
                table_mu,
                gravity,
                friction_speed_smoothing,
            )
            if has_link_contact:
                tau_contact, force_contact = _link_contact_forces_jax(
                    theta,
                    thetadot,
                    obj_pos,
                    obj_vel,
                    ox,
                    oy,
                    cphi,
                    sphi,
                    local_vertices,
                    contact_stiffness,
                    contact_damping,
                    link_mu,
                    object_radius,
                    friction_speed_smoothing,
                )
                tau = tau + tau_contact
                force_obj = force_obj + force_contact

            obj_accel = force_obj / object_mass
            object_derivative = jnp.concatenate([obj_vel, obj_accel])

        thetaddot = jnp.linalg.solve(M, tau)
        return jnp.concatenate([thetadot, thetaddot, object_derivative])

    return rhs


# ---------- pure-numpy rhs (no JAX, no JIT) ----------

def _cable_torque_np(
    theta,
    thetadot,
    T,
    routing,
    ox,
    oy,
    cphi,
    sphi,
    cable_link_mu: float = 0.0,
    friction_velocity_scale: float = 1e-3,
):
    """Analytic cable torque in pure numpy.

    Each routing point's world position has Jacobian wrt theta_i equal to a
    90-deg rotation of (point - joint_i_pivot) if i is upstream of the
    routing point's link, else zero. Each cable segment uses its local tension,
    propagated with a direction-aware capstan factor at guide bends.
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

    length_gradient = (ux @ Jvx) + (uy @ Jvy)
    length_rate = float(length_gradient @ thetadot)
    gamma = float(np.tanh(length_rate / friction_velocity_scale))
    tensions = np.full_like(ux, float(T))
    if cable_link_mu > 0.0:
        running_tension = float(T)
        for seg in range(1, len(tensions)):
            if routing[seg, 0] >= 0.0:
                dot = float(np.clip(ux[seg - 1] * ux[seg] + uy[seg - 1] * uy[seg], -1.0, 1.0))
                running_tension *= float(np.exp(gamma * cable_link_mu * np.arccos(dot)))
            tensions[seg] = running_tension

    dL_dtheta = (tensions * ux) @ Jvx + (tensions * uy) @ Jvy
    return -dL_dtheta


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-cast point-in-polygon test for a single 2D polygon."""
    x, y = point
    xs = polygon[:, 0]
    ys = polygon[:, 1]
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        yi = ys[i]
        yj = ys[j]
        intersects = (yi > y) != (yj > y)
        if intersects:
            x_cross = (xs[j] - xs[i]) * (y - yi) / (yj - yi + 1e-15) + xs[i]
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _closest_segment_contact(point: np.ndarray, polygon: np.ndarray):
    """Return closest boundary point, distance, edge index, and edge parameter."""
    starts = polygon
    ends = np.roll(polygon, -1, axis=0)
    edges = ends - starts
    edge_len2 = np.sum(edges * edges, axis=1) + 1e-15
    t = np.clip(np.sum((point[None, :] - starts) * edges, axis=1) / edge_len2, 0.0, 1.0)
    closest = starts + t[:, None] * edges
    delta = point[None, :] - closest
    dist2 = np.sum(delta * delta, axis=1)
    edge_idx = int(np.argmin(dist2))
    dist = float(np.sqrt(dist2[edge_idx]))
    return closest[edge_idx], dist, edge_idx, float(t[edge_idx])


def _convex_polygon_contact_np(
    poly_a: np.ndarray,
    poly_b: np.ndarray,
    axis_smoothing: float = 1e-6,
    support_smoothing: float = 1e-6,
):
    """SAT contact for convex polygons; normal points from A toward B."""
    if (
        np.max(poly_a[:, 0]) <= np.min(poly_b[:, 0])
        or np.max(poly_b[:, 0]) <= np.min(poly_a[:, 0])
        or np.max(poly_a[:, 1]) <= np.min(poly_b[:, 1])
        or np.max(poly_b[:, 1]) <= np.min(poly_a[:, 1])
    ):
        return False, 0.0, np.zeros(2), np.zeros(2)
    edges = np.concatenate([
        np.roll(poly_a, -1, axis=0) - poly_a,
        np.roll(poly_b, -1, axis=0) - poly_b,
    ])
    axes = np.column_stack([-edges[:, 1], edges[:, 0]])
    norms = np.linalg.norm(axes, axis=1)
    valid = norms > 1e-12
    axes = axes[valid] / norms[valid, None]
    if len(axes) == 0:
        return False, 0.0, np.zeros(2), np.zeros(2)
    proj_a = poly_a @ axes.T
    proj_b = poly_b @ axes.T
    min_a, max_a = np.min(proj_a, axis=0), np.max(proj_a, axis=0)
    min_b, max_b = np.min(proj_b, axis=0), np.max(proj_b, axis=0)
    move_positive = max_a - min_b
    move_negative = max_b - min_a
    overlaps = np.minimum(move_positive, move_negative)
    directions = np.where(move_positive <= move_negative, 1.0, -1.0)
    axis_idx = int(np.argmin(overlaps))
    depth = float(overlaps[axis_idx])
    if depth <= 0.0:
        return False, 0.0, np.zeros(2), np.zeros(2)
    candidate_normals = directions[:, None] * axes
    axis_weights = np.exp(-(overlaps - depth) / axis_smoothing)
    normal = np.sum(axis_weights[:, None] * candidate_normals, axis=0)
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    support_a = poly_a @ normal
    support_b = poly_b @ normal
    weights_a = np.exp((support_a - np.max(support_a)) / support_smoothing)
    weights_b = np.exp((np.min(support_b) - support_b) / support_smoothing)
    point_a = np.sum(poly_a * weights_a[:, None], axis=0) / np.sum(weights_a)
    point_b = np.sum(poly_b * weights_b[:, None], axis=0) / np.sum(weights_b)
    return True, depth, normal, 0.5 * (point_a + point_b)


def _link_polygons_np(ox, oy, cphi, sphi, local_vertices):
    s = local_vertices[:, :, 0]
    e = local_vertices[:, :, 1]
    return np.stack([
        ox[:, None] + s * cphi[:, None] - e * sphi[:, None],
        oy[:, None] + s * sphi[:, None] + e * cphi[:, None],
    ], axis=2)


def _self_contact_forces_np(
    theta,
    thetadot,
    ox,
    oy,
    cphi,
    sphi,
    contact: SelfContactParams,
):
    """Penalty self-contact torques and maximum link-link penetration."""
    n = len(theta)
    tau = np.zeros(n)
    local = np.asarray(contact.local_vertices, dtype=float)
    polygons = _link_polygons_np(ox, oy, cphi, sphi, local)
    max_penetration = 0.0
    joint_indices = np.arange(n)
    for link_a, link_b in _self_contact_pairs(n, contact.min_link_separation):
        active, depth, normal, point = _convex_polygon_contact_np(
            polygons[link_a], polygons[link_b],
            contact.axis_smoothing, contact.support_smoothing,
        )
        if not active:
            continue
        max_penetration = max(max_penetration, depth)
        upstream_a = joint_indices <= link_a
        upstream_b = joint_indices <= link_b
        Jax = np.where(upstream_a, -(point[1] - oy), 0.0)
        Jay = np.where(upstream_a, point[0] - ox, 0.0)
        Jbx = np.where(upstream_b, -(point[1] - oy), 0.0)
        Jby = np.where(upstream_b, point[0] - ox, 0.0)
        vel_a = np.array([Jax @ thetadot, Jay @ thetadot])
        vel_b = np.array([Jbx @ thetadot, Jby @ thetadot])
        rel_vel = vel_b - vel_a
        vn = float(rel_vel @ normal)
        normal_force = max(contact.stiffness * depth - contact.damping * min(vn, 0.0), 0.0)
        tangent_vel = rel_vel - vn * normal
        tangent_speed = float(np.linalg.norm(tangent_vel))
        force_b = normal_force * normal
        if contact.friction_mu > 0.0 and tangent_speed > 0.0:
            force_b -= (
                contact.friction_mu * normal_force * tangent_vel
                / np.sqrt(tangent_speed * tangent_speed + contact.speed_smoothing**2)
            )
        tau += Jbx * force_b[0] + Jby * force_b[1]
        tau -= Jax * force_b[0] + Jay * force_b[1]
    return tau, max_penetration


def max_self_penetration_np(theta: np.ndarray, params: RobotParams, contact: SelfContactParams) -> float:
    """Maximum SAT penetration among configured non-neighboring link pairs."""
    theta = np.asarray(theta, dtype=float)
    phi = np.cumsum(theta)
    lengths = np.asarray(params.L, dtype=float)
    dx = lengths * np.cos(phi)
    dy = lengths * np.sin(phi)
    ox = np.concatenate([np.zeros(1), np.cumsum(dx)[:-1]])
    oy = np.concatenate([np.zeros(1), np.cumsum(dy)[:-1]])
    polygons = _link_polygons_np(
        ox, oy, np.cos(phi), np.sin(phi),
        np.asarray(contact.local_vertices),
    )
    maximum = 0.0
    for link_a, link_b in _self_contact_pairs(params.n, contact.min_link_separation):
        active, depth, _, _ = _convex_polygon_contact_np(polygons[link_a], polygons[link_b])
        if active:
            maximum = max(maximum, depth)
    return maximum


def max_self_penetration_details_np(
    theta: np.ndarray, params: RobotParams, contact: SelfContactParams,
) -> tuple[float, tuple[int, int] | None]:
    """Maximum SAT penetration and the responsible link pair."""
    theta = np.asarray(theta, dtype=float)
    phi = np.cumsum(theta)
    lengths = np.asarray(params.L, dtype=float)
    dx = lengths * np.cos(phi)
    dy = lengths * np.sin(phi)
    ox = np.concatenate([np.zeros(1), np.cumsum(dx)[:-1]])
    oy = np.concatenate([np.zeros(1), np.cumsum(dy)[:-1]])
    polygons = _link_polygons_np(
        ox, oy, np.cos(phi), np.sin(phi),
        np.asarray(contact.local_vertices),
    )
    maximum = 0.0
    maximum_pair = None
    for link_a, link_b in _self_contact_pairs(params.n, contact.min_link_separation):
        active, depth, _, _ = _convex_polygon_contact_np(polygons[link_a], polygons[link_b])
        if active and depth > maximum:
            maximum = depth
            maximum_pair = (int(link_a), int(link_b))
    return maximum, maximum_pair


def _link_contact_forces_np(
    theta,
    thetadot,
    obj_pos,
    obj_vel,
    ox,
    oy,
    cphi,
    sphi,
    contact: LinkContactParams,
    radius: float,
    speed_smoothing: float,
):
    """Penalty contacts between per-link polygons and a circular object.

    Returns generalized joint torques and the net force on the object.
    """
    n = len(theta)
    tau = np.zeros(n)
    force_obj = np.zeros(2)
    local = np.asarray(contact.local_vertices, dtype=float)

    for link_i in range(n):
        s = local[link_i, :, 0]
        e = local[link_i, :, 1]
        polygon = np.column_stack([
            ox[link_i] + s * cphi[link_i] - e * sphi[link_i],
            oy[link_i] + s * sphi[link_i] + e * cphi[link_i],
        ])
        if (
            not np.all(np.isfinite(obj_pos))
            or not np.all(np.isfinite(polygon))
            or max(np.max(np.abs(obj_pos)), np.max(np.abs(polygon))) > 1e50
        ):
            continue
        boundary_point, dist, edge_idx, edge_t = _closest_segment_contact(obj_pos, polygon)
        inside = _point_in_polygon(obj_pos, polygon)
        if not inside and dist >= radius:
            continue

        if inside:
            edge = polygon[(edge_idx + 1) % len(polygon)] - polygon[edge_idx]
            signed_area = 0.5 * np.sum(
                polygon[:, 0] * np.roll(polygon[:, 1], -1)
                - np.roll(polygon[:, 0], -1) * polygon[:, 1]
            )
            if signed_area >= 0.0:
                normal = np.array([edge[1], -edge[0]], dtype=float)
            else:
                normal = np.array([-edge[1], edge[0]], dtype=float)
            norm = np.linalg.norm(normal)
            if norm < 1e-12:
                continue
            normal /= norm
            penetration = radius + dist
        else:
            normal = (obj_pos - boundary_point) / max(dist, 1e-12)
            penetration = radius - dist

        local_a = local[link_i, edge_idx]
        local_b = local[link_i, (edge_idx + 1) % len(polygon)]
        local_contact = local_a + edge_t * (local_b - local_a)
        s_c, e_c = local_contact
        contact_point = np.array([
            ox[link_i] + s_c * cphi[link_i] - e_c * sphi[link_i],
            oy[link_i] + s_c * sphi[link_i] + e_c * cphi[link_i],
        ])

        upstream = np.arange(n) <= link_i
        Jx = np.where(upstream, -(contact_point[1] - oy), 0.0)
        Jy = np.where(upstream, contact_point[0] - ox, 0.0)
        link_vel = np.array([Jx @ thetadot, Jy @ thetadot])
        rel_vel = obj_vel - link_vel
        vn = float(rel_vel @ normal)

        normal_force_mag = contact.stiffness * penetration - contact.damping * min(vn, 0.0)
        normal_force_mag = max(normal_force_mag, 0.0)
        force = normal_force_mag * normal

        tangent_vel = rel_vel - vn * normal
        tangent_speed = float(np.linalg.norm(tangent_vel))
        if tangent_speed > 0.0 and contact.link_mu > 0.0:
            force += (
                -contact.link_mu
                * normal_force_mag
                * tangent_vel
                / np.sqrt(tangent_speed * tangent_speed + speed_smoothing * speed_smoothing)
            )

        force_obj += force
        link_force = -force
        tau += Jx * link_force[0] + Jy * link_force[1]

    return tau, force_obj


def _table_friction_force_np(velocity, mass: float, mu: float, gravity: float, speed_smoothing: float):
    speed = float(np.linalg.norm(velocity))
    if speed <= 0.0 or mu <= 0.0:
        return np.zeros(2)
    return -mu * mass * gravity * velocity / np.sqrt(speed * speed + speed_smoothing * speed_smoothing)


if njit is not None:
    @njit(cache=True)
    def _smooth_max_numba(x, delta):
        return 0.5 * (x + np.sqrt(x * x + delta * delta))


    @njit(cache=True)
    def _cable_torque_numba(
        thetadot,
        T,
        routing,
        ox,
        oy,
        cphi,
        sphi,
        cable_link_mu,
        friction_velocity_scale,
        out,
    ):
        n = ox.shape[0]
        n_pts = routing.shape[0]
        px = np.empty(n_pts)
        py = np.empty(n_pts)
        ux_arr = np.empty(n_pts - 1)
        uy_arr = np.empty(n_pts - 1)
        tensions = np.empty(n_pts - 1)

        for p in range(n_pts):
            link_idx = int(routing[p, 0])
            s_off = routing[p, 1]
            e_off = routing[p, 2]
            if link_idx < 0:
                base_x = 0.0
                base_y = 0.0
                c = 1.0
                s = 0.0
            else:
                base_x = ox[link_idx]
                base_y = oy[link_idx]
                c = cphi[link_idx]
                s = sphi[link_idx]
            px[p] = base_x + s_off * c - e_off * s
            py[p] = base_y + s_off * s + e_off * c

        for seg in range(n_pts - 1):
            vx = px[seg + 1] - px[seg]
            vy = py[seg + 1] - py[seg]
            seg_len = np.sqrt(vx * vx + vy * vy) + 1e-12
            ux_arr[seg] = vx / seg_len
            uy_arr[seg] = vy / seg_len

        length_rate = 0.0
        for j in range(n):
            dL = 0.0
            for seg in range(n_pts - 1):
                link_a = int(routing[seg, 0])
                link_b = int(routing[seg + 1, 0])
                jax_a = -(py[seg] - oy[j]) if link_a >= j and link_a >= 0 else 0.0
                jay_a = px[seg] - ox[j] if link_a >= j and link_a >= 0 else 0.0
                jax_b = -(py[seg + 1] - oy[j]) if link_b >= j and link_b >= 0 else 0.0
                jay_b = px[seg + 1] - ox[j] if link_b >= j and link_b >= 0 else 0.0
                dL += ux_arr[seg] * (jax_b - jax_a) + uy_arr[seg] * (jay_b - jay_a)
            length_rate += dL * thetadot[j]

        gamma = np.tanh(length_rate / friction_velocity_scale)
        running_tension = T
        for seg in range(n_pts - 1):
            if seg > 0 and cable_link_mu > 0.0 and routing[seg, 0] >= 0.0:
                dot = ux_arr[seg - 1] * ux_arr[seg] + uy_arr[seg - 1] * uy_arr[seg]
                if dot < -1.0:
                    dot = -1.0
                elif dot > 1.0:
                    dot = 1.0
                running_tension *= np.exp(gamma * cable_link_mu * np.arccos(dot))
            tensions[seg] = running_tension

        for j in range(n):
            dL = 0.0
            for seg in range(n_pts - 1):
                ux = ux_arr[seg]
                uy = uy_arr[seg]

                link_a = int(routing[seg, 0])
                link_b = int(routing[seg + 1, 0])
                if link_a >= j and link_a >= 0:
                    jax_a = -(py[seg] - oy[j])
                    jay_a = px[seg] - ox[j]
                else:
                    jax_a = 0.0
                    jay_a = 0.0
                if link_b >= j and link_b >= 0:
                    jax_b = -(py[seg + 1] - oy[j])
                    jay_b = px[seg + 1] - ox[j]
                else:
                    jax_b = 0.0
                    jay_b = 0.0
                dL += tensions[seg] * (ux * (jax_b - jax_a) + uy * (jay_b - jay_a))
            out[j] = -dL


    @njit(cache=True)
    def _point_in_polygon_numba(obj_x, obj_y, poly_x, poly_y):
        inside = False
        j = poly_x.shape[0] - 1
        for i in range(poly_x.shape[0]):
            yi = poly_y[i]
            yj = poly_y[j]
            if (yi > obj_y) != (yj > obj_y):
                x_cross = (poly_x[j] - poly_x[i]) * (obj_y - yi) / (yj - yi + 1e-15) + poly_x[i]
                if obj_x < x_cross:
                    inside = not inside
            j = i
        return inside


    @njit(cache=True)
    def _link_contact_forces_numba(
        theta,
        thetadot,
        obj_pos,
        obj_vel,
        ox,
        oy,
        cphi,
        sphi,
        local_vertices,
        stiffness,
        damping,
        link_mu,
        radius,
        speed_smoothing,
        tau,
        force_obj,
    ):
        n = theta.shape[0]
        p_count = local_vertices.shape[1]
        poly_x = np.empty(p_count)
        poly_y = np.empty(p_count)

        for link_i in range(n):
            finite_ok = True
            max_abs = max(abs(obj_pos[0]), abs(obj_pos[1]))
            for p in range(p_count):
                s_loc = local_vertices[link_i, p, 0]
                e_loc = local_vertices[link_i, p, 1]
                x = ox[link_i] + s_loc * cphi[link_i] - e_loc * sphi[link_i]
                y = oy[link_i] + s_loc * sphi[link_i] + e_loc * cphi[link_i]
                poly_x[p] = x
                poly_y[p] = y
                if not np.isfinite(x) or not np.isfinite(y):
                    finite_ok = False
                max_abs = max(max_abs, abs(x), abs(y))
            if not np.isfinite(obj_pos[0]) or not np.isfinite(obj_pos[1]) or not finite_ok or max_abs > 1e50:
                continue

            best_dist2 = 1e300
            best_edge = 0
            best_t = 0.0
            best_x = 0.0
            best_y = 0.0
            for p in range(p_count):
                q = (p + 1) % p_count
                ex = poly_x[q] - poly_x[p]
                ey = poly_y[q] - poly_y[p]
                edge_len2 = ex * ex + ey * ey + 1e-15
                edge_t = ((obj_pos[0] - poly_x[p]) * ex + (obj_pos[1] - poly_y[p]) * ey) / edge_len2
                if edge_t < 0.0:
                    edge_t = 0.0
                elif edge_t > 1.0:
                    edge_t = 1.0
                cx = poly_x[p] + edge_t * ex
                cy = poly_y[p] + edge_t * ey
                dx = obj_pos[0] - cx
                dy = obj_pos[1] - cy
                dist2 = dx * dx + dy * dy
                if dist2 < best_dist2:
                    best_dist2 = dist2
                    best_edge = p
                    best_t = edge_t
                    best_x = cx
                    best_y = cy

            dist = np.sqrt(best_dist2)
            inside = _point_in_polygon_numba(obj_pos[0], obj_pos[1], poly_x, poly_y)
            if (not inside) and dist >= radius:
                continue

            if inside:
                edge_next = (best_edge + 1) % p_count
                edge_x = poly_x[edge_next] - poly_x[best_edge]
                edge_y = poly_y[edge_next] - poly_y[best_edge]
                signed_area = 0.0
                for p in range(p_count):
                    q = (p + 1) % p_count
                    signed_area += poly_x[p] * poly_y[q] - poly_x[q] * poly_y[p]
                signed_area *= 0.5
                if signed_area >= 0.0:
                    normal_x = edge_y
                    normal_y = -edge_x
                else:
                    normal_x = -edge_y
                    normal_y = edge_x
                norm = np.sqrt(normal_x * normal_x + normal_y * normal_y)
                if norm < 1e-12:
                    continue
                normal_x /= norm
                normal_y /= norm
                penetration = radius + dist
            else:
                inv_dist = 1.0 / max(dist, 1e-12)
                normal_x = (obj_pos[0] - best_x) * inv_dist
                normal_y = (obj_pos[1] - best_y) * inv_dist
                penetration = radius - dist

            edge_next = (best_edge + 1) % p_count
            s_c = local_vertices[link_i, best_edge, 0] + best_t * (
                local_vertices[link_i, edge_next, 0] - local_vertices[link_i, best_edge, 0]
            )
            e_c = local_vertices[link_i, best_edge, 1] + best_t * (
                local_vertices[link_i, edge_next, 1] - local_vertices[link_i, best_edge, 1]
            )
            contact_x = ox[link_i] + s_c * cphi[link_i] - e_c * sphi[link_i]
            contact_y = oy[link_i] + s_c * sphi[link_i] + e_c * cphi[link_i]

            link_vx = 0.0
            link_vy = 0.0
            for j in range(link_i + 1):
                Jx = -(contact_y - oy[j])
                Jy = contact_x - ox[j]
                link_vx += Jx * thetadot[j]
                link_vy += Jy * thetadot[j]

            rel_vx = obj_vel[0] - link_vx
            rel_vy = obj_vel[1] - link_vy
            vn = rel_vx * normal_x + rel_vy * normal_y
            normal_force_mag = stiffness * penetration - damping * min(vn, 0.0)
            normal_force_mag = max(normal_force_mag, 0.0)
            force_x = normal_force_mag * normal_x
            force_y = normal_force_mag * normal_y

            tangent_vx = rel_vx - vn * normal_x
            tangent_vy = rel_vy - vn * normal_y
            tangent_speed = np.sqrt(tangent_vx * tangent_vx + tangent_vy * tangent_vy)
            if tangent_speed > 0.0 and link_mu > 0.0:
                denom = np.sqrt(tangent_speed * tangent_speed + speed_smoothing * speed_smoothing)
                force_x += -link_mu * normal_force_mag * tangent_vx / denom
                force_y += -link_mu * normal_force_mag * tangent_vy / denom

            force_obj[0] += force_x
            force_obj[1] += force_y
            link_force_x = -force_x
            link_force_y = -force_y
            for j in range(link_i + 1):
                Jx = -(contact_y - oy[j])
                Jy = contact_x - ox[j]
                tau[j] += Jx * link_force_x + Jy * link_force_y


    @njit(cache=True)
    def _self_contact_forces_numba(
        thetadot,
        ox,
        oy,
        cphi,
        sphi,
        local_vertices,
        min_link_separation,
        stiffness,
        damping,
        friction_mu,
        speed_smoothing,
        axis_smoothing,
        support_smoothing,
        tau,
    ):
        n = ox.shape[0]
        max_penetration = 0.0
        sum_penetration_sq = 0.0
        p_count = local_vertices.shape[1]
        poly_x = np.empty((n, p_count))
        poly_y = np.empty((n, p_count))
        axis_depths = np.empty(2 * p_count)
        axis_xs = np.empty(2 * p_count)
        axis_ys = np.empty(2 * p_count)
        for link_i in range(n):
            for p in range(p_count):
                s_local = local_vertices[link_i, p, 0]
                e_local = local_vertices[link_i, p, 1]
                poly_x[link_i, p] = ox[link_i] + s_local * cphi[link_i] - e_local * sphi[link_i]
                poly_y[link_i, p] = oy[link_i] + s_local * sphi[link_i] + e_local * cphi[link_i]

        for link_a in range(n):
            for link_b in range(link_a + min_link_separation, n):
                min_ax = poly_x[link_a, 0]
                max_ax = min_ax
                min_ay = poly_y[link_a, 0]
                max_ay = min_ay
                min_bx = poly_x[link_b, 0]
                max_bx = min_bx
                min_by = poly_y[link_b, 0]
                max_by = min_by
                for p in range(1, p_count):
                    min_ax = min(min_ax, poly_x[link_a, p])
                    max_ax = max(max_ax, poly_x[link_a, p])
                    min_ay = min(min_ay, poly_y[link_a, p])
                    max_ay = max(max_ay, poly_y[link_a, p])
                    min_bx = min(min_bx, poly_x[link_b, p])
                    max_bx = max(max_bx, poly_x[link_b, p])
                    min_by = min(min_by, poly_y[link_b, p])
                    max_by = max(max_by, poly_y[link_b, p])
                if max_ax <= min_bx or max_bx <= min_ax or max_ay <= min_by or max_by <= min_ay:
                    continue

                colliding = True
                min_overlap = 1e300
                normal_x = 0.0
                normal_y = 0.0
                axis_count = 0
                for source in range(2):
                    link_source = link_a if source == 0 else link_b
                    for edge_i in range(p_count):
                        edge_j = (edge_i + 1) % p_count
                        edge_x = poly_x[link_source, edge_j] - poly_x[link_source, edge_i]
                        edge_y = poly_y[link_source, edge_j] - poly_y[link_source, edge_i]
                        axis_x = -edge_y
                        axis_y = edge_x
                        axis_norm = np.sqrt(axis_x * axis_x + axis_y * axis_y)
                        if axis_norm <= 1e-12:
                            continue
                        axis_x /= axis_norm
                        axis_y /= axis_norm
                        proj_a_min = poly_x[link_a, 0] * axis_x + poly_y[link_a, 0] * axis_y
                        proj_a_max = proj_a_min
                        proj_b_min = poly_x[link_b, 0] * axis_x + poly_y[link_b, 0] * axis_y
                        proj_b_max = proj_b_min
                        for p in range(1, p_count):
                            proj_a = poly_x[link_a, p] * axis_x + poly_y[link_a, p] * axis_y
                            proj_b = poly_x[link_b, p] * axis_x + poly_y[link_b, p] * axis_y
                            proj_a_min = min(proj_a_min, proj_a)
                            proj_a_max = max(proj_a_max, proj_a)
                            proj_b_min = min(proj_b_min, proj_b)
                            proj_b_max = max(proj_b_max, proj_b)
                        move_positive = proj_a_max - proj_b_min
                        move_negative = proj_b_max - proj_a_min
                        overlap = min(move_positive, move_negative)
                        if overlap <= 0.0:
                            colliding = False
                            break
                        direction = 1.0 if move_positive <= move_negative else -1.0
                        axis_depths[axis_count] = overlap
                        axis_xs[axis_count] = direction * axis_x
                        axis_ys[axis_count] = direction * axis_y
                        axis_count += 1
                        if overlap < min_overlap:
                            min_overlap = overlap
                            normal_x = direction * axis_x
                            normal_y = direction * axis_y
                    if not colliding:
                        break
                if not colliding:
                    continue
                max_penetration = max(max_penetration, min_overlap)
                sum_penetration_sq += min_overlap * min_overlap

                normal_x = 0.0
                normal_y = 0.0
                for axis_i in range(axis_count):
                    weight = np.exp(-(axis_depths[axis_i] - min_overlap) / axis_smoothing)
                    normal_x += weight * axis_xs[axis_i]
                    normal_y += weight * axis_ys[axis_i]
                normal_norm = np.sqrt(normal_x * normal_x + normal_y * normal_y)
                if normal_norm <= 1e-12:
                    continue
                normal_x /= normal_norm
                normal_y /= normal_norm

                best_proj_a = -1e300
                best_proj_b = 1e300
                for p in range(p_count):
                    projection_a = poly_x[link_a, p] * normal_x + poly_y[link_a, p] * normal_y
                    projection_b = poly_x[link_b, p] * normal_x + poly_y[link_b, p] * normal_y
                    if projection_a > best_proj_a:
                        best_proj_a = projection_a
                    if projection_b < best_proj_b:
                        best_proj_b = projection_b
                support_ax = 0.0
                support_ay = 0.0
                support_bx = 0.0
                support_by = 0.0
                weight_sum_a = 0.0
                weight_sum_b = 0.0
                for p in range(p_count):
                    projection_a = poly_x[link_a, p] * normal_x + poly_y[link_a, p] * normal_y
                    projection_b = poly_x[link_b, p] * normal_x + poly_y[link_b, p] * normal_y
                    weight_a = np.exp((projection_a - best_proj_a) / support_smoothing)
                    weight_b = np.exp((best_proj_b - projection_b) / support_smoothing)
                    support_ax += weight_a * poly_x[link_a, p]
                    support_ay += weight_a * poly_y[link_a, p]
                    support_bx += weight_b * poly_x[link_b, p]
                    support_by += weight_b * poly_y[link_b, p]
                    weight_sum_a += weight_a
                    weight_sum_b += weight_b
                contact_x = 0.5 * (support_ax / weight_sum_a + support_bx / weight_sum_b)
                contact_y = 0.5 * (support_ay / weight_sum_a + support_by / weight_sum_b)

                vel_ax = 0.0
                vel_ay = 0.0
                vel_bx = 0.0
                vel_by = 0.0
                for j in range(link_b + 1):
                    Jx = -(contact_y - oy[j])
                    Jy = contact_x - ox[j]
                    if j <= link_a:
                        vel_ax += Jx * thetadot[j]
                        vel_ay += Jy * thetadot[j]
                    vel_bx += Jx * thetadot[j]
                    vel_by += Jy * thetadot[j]
                rel_vx = vel_bx - vel_ax
                rel_vy = vel_by - vel_ay
                vn = rel_vx * normal_x + rel_vy * normal_y
                force_mag = max(stiffness * min_overlap - damping * min(vn, 0.0), 0.0)
                force_x = force_mag * normal_x
                force_y = force_mag * normal_y
                tangent_vx = rel_vx - vn * normal_x
                tangent_vy = rel_vy - vn * normal_y
                tangent_speed = np.sqrt(tangent_vx * tangent_vx + tangent_vy * tangent_vy)
                if friction_mu > 0.0 and tangent_speed > 0.0:
                    denom = np.sqrt(tangent_speed * tangent_speed + speed_smoothing * speed_smoothing)
                    force_x -= friction_mu * force_mag * tangent_vx / denom
                    force_y -= friction_mu * force_mag * tangent_vy / denom

                for j in range(link_b + 1):
                    Jx = -(contact_y - oy[j])
                    Jy = contact_x - ox[j]
                    tau[j] += Jx * force_x + Jy * force_y
                    if j <= link_a:
                        tau[j] -= Jx * force_x + Jy * force_y
        return max_penetration, sum_penetration_sq


    @njit(cache=True)
    def _project_self_contact_numba(
        theta,
        L,
        m,
        r,
        Iz,
        local_vertices,
        min_link_separation,
        axis_smoothing,
        support_smoothing,
        tolerance,
        max_iterations,
    ):
        """Mass-weighted position projection for hard non-penetration."""
        n = theta.shape[0]
        correction_total = np.zeros(n)
        zero_velocity = np.zeros(n)
        tau = np.zeros(n)
        max_penetration = 0.0

        for _ in range(max_iterations):
            phi = np.empty(n)
            cphi = np.empty(n)
            sphi = np.empty(n)
            ox = np.empty(n)
            oy = np.empty(n)
            cx = np.empty(n)
            cy = np.empty(n)
            angle = 0.0
            x = 0.0
            yy = 0.0
            for i in range(n):
                angle += theta[i]
                phi[i] = angle
                cphi[i] = np.cos(angle)
                sphi[i] = np.sin(angle)
                ox[i] = x
                oy[i] = yy
                cx[i] = x + r[i] * cphi[i]
                cy[i] = yy + r[i] * sphi[i]
                x += L[i] * cphi[i]
                yy += L[i] * sphi[i]

            tau[:] = 0.0
            max_penetration, sum_penetration_sq = _self_contact_forces_numba(
                zero_velocity, ox, oy, cphi, sphi, local_vertices,
                min_link_separation, 1.0, 0.0, 0.0, 1.0,
                axis_smoothing, support_smoothing, tau,
            )
            if max_penetration <= tolerance:
                break

            mass_matrix = np.empty((n, n))
            for a in range(n):
                for b in range(n):
                    total = 0.0
                    start = a if a > b else b
                    for k in range(start, n):
                        Jxa = -(cy[k] - oy[a])
                        Jya = cx[k] - ox[a]
                        Jxb = -(cy[k] - oy[b])
                        Jyb = cx[k] - ox[b]
                        total += m[k] * (Jxa * Jxb + Jya * Jyb) + Iz[k]
                    mass_matrix[a, b] = total

            direction = np.linalg.solve(mass_matrix, tau)
            directional_compliance = np.dot(tau, direction)
            if directional_compliance <= 1e-30 or not np.isfinite(directional_compliance):
                break
            scale = 0.8 * sum_penetration_sq / directional_compliance
            increment = scale * direction
            # A bounded angular correction keeps a pathological deep overlap
            # from throwing the chain through another link in one iteration.
            max_increment = np.max(np.abs(increment))
            if max_increment > 0.10:
                increment *= 0.10 / max_increment
            theta += increment
            correction_total += increment

        return correction_total, max_penetration


    @njit(cache=True)
    def _rhs_numba_core(
        y,
        T_L,
        T_R,
        delta,
        L,
        m,
        r,
        Iz,
        k_spring,
        theta_rest,
        theta_min,
        theta_max,
        k_stop,
        damping_alpha,
        routing_L,
        routing_R,
        cable_link_mu,
        cable_friction_velocity_scale,
        has_object,
        object_radius,
        object_mass,
        table_mu,
        gravity,
        friction_speed_smoothing,
        has_link_contact,
        local_vertices,
        contact_stiffness,
        contact_damping,
        link_mu,
        has_self_contact,
        self_vertices,
        self_min_link_separation,
        self_stiffness,
        self_damping,
        self_friction_mu,
        self_speed_smoothing,
        self_axis_smoothing,
        self_support_smoothing,
    ):
        n = L.shape[0]
        theta = y[:n]
        thetadot = y[n:2 * n]
        out = np.empty(y.shape[0])
        phi = np.empty(n)
        cphi = np.empty(n)
        sphi = np.empty(n)
        ox = np.empty(n)
        oy = np.empty(n)
        cx = np.empty(n)
        cy = np.empty(n)

        angle = 0.0
        x = 0.0
        yy = 0.0
        for i in range(n):
            angle += theta[i]
            phi[i] = angle
            cphi[i] = np.cos(angle)
            sphi[i] = np.sin(angle)
            ox[i] = x
            oy[i] = yy
            cx[i] = x + r[i] * cphi[i]
            cy[i] = yy + r[i] * sphi[i]
            x += L[i] * cphi[i]
            yy += L[i] * sphi[i]

        M = np.empty((n, n))
        for a in range(n):
            for b in range(n):
                total = 0.0
                start = a if a > b else b
                for k in range(start, n):
                    Jxa = -(cy[k] - oy[a])
                    Jya = cx[k] - ox[a]
                    Jxb = -(cy[k] - oy[b])
                    Jyb = cx[k] - ox[b]
                    total += m[k] * (Jxa * Jxb + Jya * Jyb) + Iz[k]
                M[a, b] = total

        tau = np.empty(n)
        cable_L = np.empty(n)
        cable_R = np.empty(n)
        _cable_torque_numba(
            thetadot, T_L, routing_L, ox, oy, cphi, sphi,
            cable_link_mu, cable_friction_velocity_scale, cable_L,
        )
        _cable_torque_numba(
            thetadot, T_R, routing_R, ox, oy, cphi, sphi,
            cable_link_mu, cable_friction_velocity_scale, cable_R,
        )
        for i in range(n):
            over = _smooth_max_numba(theta[i] - theta_max[i], delta)
            under = -_smooth_max_numba(-(theta[i] - theta_min[i]), delta)
            tau_limit = -k_stop[i] * (over + under)
            tau[i] = (
                -k_spring[i] * (theta[i] - theta_rest[i])
                -damping_alpha * k_spring[i] * thetadot[i]
                + tau_limit
                + cable_L[i]
                + cable_R[i]
            )

        if has_self_contact:
            _self_contact_forces_numba(
                thetadot, ox, oy, cphi, sphi, self_vertices,
                self_min_link_separation, self_stiffness, self_damping,
                self_friction_mu, self_speed_smoothing, self_axis_smoothing,
                self_support_smoothing, tau,
            )

        if has_object:
            obj_pos = y[2 * n:2 * n + 2]
            obj_vel = y[2 * n + 2:2 * n + 4]
            force_obj = np.zeros(2)
            speed = np.sqrt(obj_vel[0] * obj_vel[0] + obj_vel[1] * obj_vel[1])
            if speed > 0.0 and table_mu > 0.0:
                denom = np.sqrt(speed * speed + friction_speed_smoothing * friction_speed_smoothing)
                scale = -table_mu * object_mass * gravity / denom
                force_obj[0] = scale * obj_vel[0]
                force_obj[1] = scale * obj_vel[1]
            if has_link_contact:
                _link_contact_forces_numba(
                    theta,
                    thetadot,
                    obj_pos,
                    obj_vel,
                    ox,
                    oy,
                    cphi,
                    sphi,
                    local_vertices,
                    contact_stiffness,
                    contact_damping,
                    link_mu,
                    object_radius,
                    friction_speed_smoothing,
                    tau,
                    force_obj,
                )

        thetaddot = np.linalg.solve(M, tau)
        for i in range(n):
            out[i] = thetadot[i]
            out[n + i] = thetaddot[i]

        if has_object:
            out[2 * n] = y[2 * n + 2]
            out[2 * n + 1] = y[2 * n + 3]
            out[2 * n + 2] = force_obj[0] / object_mass
            out[2 * n + 3] = force_obj[1] / object_mass
        return out


def make_static_residual_np(
    params: RobotParams,
    tension_left: Callable[[float], float],
    tension_right: Callable[[float], float],
    limit_smoothing: float = 1e-2,
    self_contact: SelfContactParams | None = None,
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
    cable_link_mu = float(params.cable_link_mu)
    friction_velocity_scale = float(params.cable_friction_velocity_scale)
    stationary = np.zeros(n)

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
        tau_cable_L = _cable_torque_np(
            theta, stationary, T_L, routing_L, ox, oy, cphi, sphi,
            cable_link_mu, friction_velocity_scale,
        )
        tau_cable_R = _cable_torque_np(
            theta, stationary, T_R, routing_R, ox, oy, cphi, sphi,
            cable_link_mu, friction_velocity_scale,
        )
        tau = tau_spring + tau_limit + tau_cable_L + tau_cable_R
        if self_contact is not None:
            tau_self, _ = _self_contact_forces_np(
                theta, stationary, ox, oy, cphi, sphi, self_contact,
            )
            tau = tau + tau_self
        return tau

    return residual


def make_rhs_np(
    params: RobotParams,
    tension_left: Callable[[float], float],
    tension_right: Callable[[float], float],
    limit_smoothing: float = 1e-2,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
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
    cable_link_mu = float(params.cable_link_mu)
    friction_velocity_scale = float(params.cable_friction_velocity_scale)
    tri = np.tri(n)

    def smooth_max(x):
        return 0.5 * (x + np.sqrt(x * x + delta * delta))

    has_object = object_params is not None

    def rhs(t, y):
        theta = y[:n]
        thetadot = y[n:2 * n]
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
        tau_cable_L = _cable_torque_np(
            theta, thetadot, T_L, routing_L, ox, oy, cphi, sphi,
            cable_link_mu, friction_velocity_scale,
        )
        tau_cable_R = _cable_torque_np(
            theta, thetadot, T_R, routing_R, ox, oy, cphi, sphi,
            cable_link_mu, friction_velocity_scale,
        )

        tau = tau_spring + tau_damp + tau_limit + tau_cable_L + tau_cable_R
        if self_contact is not None:
            tau_self, _ = _self_contact_forces_np(
                theta, thetadot, ox, oy, cphi, sphi, self_contact,
            )
            tau = tau + tau_self
        object_derivative = np.empty(0)
        if has_object:
            assert object_params is not None
            obj_pos = y[2 * n:2 * n + 2]
            obj_vel = y[2 * n + 2:2 * n + 4]
            force_obj = _table_friction_force_np(
                obj_vel,
                object_params.mass,
                object_params.table_mu,
                object_params.gravity,
                object_params.friction_speed_smoothing,
            )
            if link_contact is not None:
                tau_contact, force_contact = _link_contact_forces_np(
                    theta,
                    thetadot,
                    obj_pos,
                    obj_vel,
                    ox,
                    oy,
                    cphi,
                    sphi,
                    link_contact,
                    object_params.radius,
                    object_params.friction_speed_smoothing,
                )
                tau = tau + tau_contact
                force_obj = force_obj + force_contact

            obj_accel = force_obj / object_params.mass
            object_derivative = np.concatenate([obj_vel, obj_accel])

        thetaddot = np.linalg.solve(M, tau)
        return np.concatenate([thetadot, thetaddot, object_derivative])

    return rhs


def make_rhs_numba(
    params: RobotParams,
    tension_left: Callable[[float], float],
    tension_right: Callable[[float], float],
    limit_smoothing: float = 1e-2,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
):
    """Numba-compiled equivalent of `make_rhs_np` for SciPy solvers."""
    if njit is None:
        raise RuntimeError("Numba is not installed. Install `numba` or pass --numpy.")

    core_args = _prepare_numba_core_args(
        params, object_params, link_contact, self_contact,
    )

    def rhs(t, y):
        return _rhs_numba_core(
            y,
            float(tension_left(t)),
            float(tension_right(t)),
            float(limit_smoothing),
            *core_args,
        )

    return rhs


def _prepare_numba_core_args(
    params: RobotParams,
    object_params: CylinderObjectParams | None,
    link_contact: LinkContactParams | None,
    self_contact: SelfContactParams | None,
):
    """Pack the immutable arguments shared by Numba RHS and integrator calls."""
    n = params.n
    L = np.asarray(params.L, dtype=np.float64)
    m = np.asarray(params.m, dtype=np.float64)
    r = np.asarray(params.r, dtype=np.float64)
    Iz = np.asarray(params.Iz, dtype=np.float64)
    k_spring = np.asarray(params.k_spring, dtype=np.float64)
    theta_rest = np.asarray(params.theta_rest, dtype=np.float64)
    theta_min = np.asarray(params.theta_min, dtype=np.float64)
    theta_max = np.asarray(params.theta_max, dtype=np.float64)
    k_stop = np.asarray(params.k_stop, dtype=np.float64)
    damping_alpha = float(params.damping_alpha)
    routing_L = np.asarray(params.routing_left, dtype=np.float64)
    routing_R = np.asarray(params.routing_right, dtype=np.float64)
    cable_link_mu = float(params.cable_link_mu)
    cable_friction_velocity_scale = float(params.cable_friction_velocity_scale)

    has_object = object_params is not None
    if object_params is None:
        object_radius = 0.0
        object_mass = 1.0
        table_mu = 0.0
        gravity = 0.0
        friction_speed_smoothing = 1.0
    else:
        object_radius = float(object_params.radius)
        object_mass = float(object_params.mass)
        table_mu = float(object_params.table_mu)
        gravity = float(object_params.gravity)
        friction_speed_smoothing = float(object_params.friction_speed_smoothing)

    has_link_contact = link_contact is not None
    if link_contact is None:
        local_vertices = np.zeros((n, 1, 2), dtype=np.float64)
        contact_stiffness = 0.0
        contact_damping = 0.0
        link_mu = 0.0
    else:
        local_vertices = np.asarray(link_contact.local_vertices, dtype=np.float64)
        contact_stiffness = float(link_contact.stiffness)
        contact_damping = float(link_contact.damping)
        link_mu = float(link_contact.link_mu)

    has_self_contact = self_contact is not None
    if self_contact is None:
        self_vertices = np.zeros((n, 1, 2), dtype=np.float64)
        self_min_link_separation = n + 1
        self_stiffness = 0.0
        self_damping = 0.0
        self_friction_mu = 0.0
        self_speed_smoothing = 1.0
        self_axis_smoothing = 1.0
        self_support_smoothing = 1.0
    else:
        self_vertices = np.asarray(self_contact.local_vertices, dtype=np.float64)
        self_min_link_separation = int(self_contact.min_link_separation)
        self_stiffness = float(self_contact.stiffness)
        self_damping = float(self_contact.damping)
        self_friction_mu = float(self_contact.friction_mu)
        self_speed_smoothing = float(self_contact.speed_smoothing)
        self_axis_smoothing = float(self_contact.axis_smoothing)
        self_support_smoothing = float(self_contact.support_smoothing)

    return (
        L, m, r, Iz, k_spring, theta_rest, theta_min, theta_max, k_stop,
        damping_alpha, routing_L, routing_R, cable_link_mu,
        cable_friction_velocity_scale, has_object, object_radius, object_mass,
        table_mu, gravity, friction_speed_smoothing, has_link_contact,
        local_vertices, contact_stiffness, contact_damping, link_mu,
        has_self_contact, self_vertices, self_min_link_separation,
        self_stiffness, self_damping, self_friction_mu, self_speed_smoothing,
        self_axis_smoothing, self_support_smoothing,
    )


def make_fixed_step_numba_integrator(
    params: RobotParams,
    limit_smoothing: float = 1e-2,
    object_params: CylinderObjectParams | None = None,
    link_contact: LinkContactParams | None = None,
    self_contact: SelfContactParams | None = None,
    projection_tolerance: float = 2e-5,
    projection_iterations: int = 8,
):
    """Return a compiled RK4 + hard-contact integrator.

    Cable tensions are supplied at every half-step. Keeping the complete time
    loop inside Numba avoids Python callbacks. Self-contact and joint stops are
    projected as hard constraints, removing their artificial penalty-spring
    frequencies while preserving the unconstrained equations of motion.
    """
    if njit is None:
        raise RuntimeError("Numba is not installed.")

    core_args = _prepare_numba_core_args(
        params, object_params, link_contact, self_contact,
    )
    dynamics_args_list = list(core_args)
    dynamics_args_list[8] = np.zeros_like(dynamics_args_list[8])
    dynamics_args_list[25] = False
    dynamics_args = tuple(dynamics_args_list)
    theta_min = np.asarray(params.theta_min, dtype=np.float64)
    theta_max = np.asarray(params.theta_max, dtype=np.float64)
    L = np.asarray(params.L, dtype=np.float64)
    m = np.asarray(params.m, dtype=np.float64)
    r = np.asarray(params.r, dtype=np.float64)
    Iz = np.asarray(params.Iz, dtype=np.float64)
    has_hard_self_contact = self_contact is not None
    if self_contact is None:
        self_vertices = np.zeros((params.n, 1, 2), dtype=np.float64)
        self_min_link_separation = params.n + 1
        self_axis_smoothing = 1.0
        self_support_smoothing = 1.0
    else:
        self_vertices = np.asarray(self_contact.local_vertices, dtype=np.float64)
        self_min_link_separation = int(self_contact.min_link_separation)
        self_axis_smoothing = float(self_contact.axis_smoothing)
        self_support_smoothing = float(self_contact.support_smoothing)
    delta = float(limit_smoothing)
    projection_tolerance = float(projection_tolerance)
    projection_iterations = int(projection_iterations)
    n_joints = int(params.n)

    @njit
    def integrate(y0, tension_left_half_steps, tension_right_half_steps, dt, substeps_per_frame):
        n_frames = (tension_left_half_steps.shape[0] - 1) // (2 * substeps_per_frame) + 1
        state_size = y0.shape[0]
        output = np.empty((n_frames, state_size))
        output[0] = y0
        y = y0.copy()
        half_index = 0

        for frame_i in range(1, n_frames):
            for _ in range(substeps_per_frame):
                k1 = _rhs_numba_core(
                    y, tension_left_half_steps[half_index],
                    tension_right_half_steps[half_index], delta, *dynamics_args,
                )
                y2 = y + 0.5 * dt * k1
                k2 = _rhs_numba_core(
                    y2, tension_left_half_steps[half_index + 1],
                    tension_right_half_steps[half_index + 1], delta, *dynamics_args,
                )
                y3 = y + 0.5 * dt * k2
                k3 = _rhs_numba_core(
                    y3, tension_left_half_steps[half_index + 1],
                    tension_right_half_steps[half_index + 1], delta, *dynamics_args,
                )
                y4 = y + dt * k3
                k4 = _rhs_numba_core(
                    y4, tension_left_half_steps[half_index + 2],
                    tension_right_half_steps[half_index + 2], delta, *dynamics_args,
                )
                y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                correction = np.zeros(n_joints)
                if has_hard_self_contact:
                    correction, _ = _project_self_contact_numba(
                        y[:n_joints], L, m, r, Iz, self_vertices,
                        self_min_link_separation, self_axis_smoothing,
                        self_support_smoothing, projection_tolerance,
                        projection_iterations,
                    )
                for joint_i in range(n_joints):
                    if y[joint_i] < theta_min[joint_i]:
                        correction[joint_i] += theta_min[joint_i] - y[joint_i]
                        y[joint_i] = theta_min[joint_i]
                        if y[n_joints + joint_i] < 0.0:
                            y[n_joints + joint_i] = 0.0
                    elif y[joint_i] > theta_max[joint_i]:
                        correction[joint_i] += theta_max[joint_i] - y[joint_i]
                        y[joint_i] = theta_max[joint_i]
                        if y[n_joints + joint_i] > 0.0:
                            y[n_joints + joint_i] = 0.0
                    velocity_correction = correction[joint_i] / dt
                    velocity_correction = min(max(velocity_correction, -5.0), 5.0)
                    y[n_joints + joint_i] += velocity_correction
                half_index += 2
            output[frame_i] = y
        return output

    return integrate


def make_cable_torque_numba(params: RobotParams):
    """Return a compiled cable-torque evaluator for external physics engines."""
    if njit is None:
        raise RuntimeError("Numba is not installed.")
    n = params.n
    lengths = np.asarray(params.L, dtype=np.float64)
    routing_L = np.asarray(params.routing_left, dtype=np.float64)
    routing_R = np.asarray(params.routing_right, dtype=np.float64)
    cable_link_mu = float(params.cable_link_mu)
    velocity_scale = float(params.cable_friction_velocity_scale)

    @njit
    def evaluate(theta, thetadot, tension_left, tension_right):
        ox = np.empty(n)
        oy = np.empty(n)
        cphi = np.empty(n)
        sphi = np.empty(n)
        angle = 0.0
        x = 0.0
        y = 0.0
        for i in range(n):
            angle += theta[i]
            cphi[i] = np.cos(angle)
            sphi[i] = np.sin(angle)
            ox[i] = x
            oy[i] = y
            # The next routing point is expressed at the next joint; its
            # location is already encoded in the routing table.
            if i + 1 < n:
                x += lengths[i] * cphi[i]
                y += lengths[i] * sphi[i]
        torque_left = np.empty(n)
        torque_right = np.empty(n)
        _cable_torque_numba(
            thetadot, tension_left, routing_L, ox, oy, cphi, sphi,
            cable_link_mu, velocity_scale, torque_left,
        )
        _cable_torque_numba(
            thetadot, tension_right, routing_R, ox, oy, cphi, sphi,
            cable_link_mu, velocity_scale, torque_right,
        )
        return torque_left + torque_right

    return evaluate
