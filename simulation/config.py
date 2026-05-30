"""Single point of truth for all simulation parameters.

Edit values here to match your physical robot. All units SI:
  - lengths: meters
  - masses: kg
  - inertias: kg * m^2
  - stiffness: N * m / rad
  - tension: N
  - angles: radians (unless suffix `_DEG`)
  - time: seconds

Per-link parameters are arrays of length N_LINKS. The defaults use a geometric
gamma-scaling shorthand (each link is gamma * the previous one in size); replace
any line with an explicit np.array([...]) of measured values once you have them.
"""

import numpy as np
import jax.numpy as jnp


# ===== chain geometry =====
N_LINKS = 25
GAMMA = 0.91398                                       # used only for defaults below
_g = np.array([GAMMA**i for i in range(N_LINKS)])    # (n,) scaling per link

LINK_LENGTHS       = 0.04295  * _g                    # meters
LINK_MASSES        = 0.030 * _g**3                    # kg (volume ~ gamma^3)
LINK_COM_OFFSETS   = LINK_LENGTHS / 2                 # m along link from proximal joint
LINK_INERTIAS      = LINK_MASSES * LINK_LENGTHS**2 / 12   # slender-rod approx
SPRING_STIFFNESS   = 0.20  * _g**3                    # N*m/rad per joint

# Visual rigid-body outline for each link. Points are ordered around the
# polygon in each link's local frame, where +s is along the link and +e is
# perpendicular to the left cable side.
#
# LINK_SHAPE_COORDS = "normalized":
#   point[:, 0] is s / LINK_LENGTHS[i]
#   point[:, 1] is e / LINK_SHAPE_HALF_WIDTHS[i]
# LINK_SHAPE_COORDS = "meters":
#   points are literal (s, e) local coordinates in meters. In this mode you can
#   provide either one shared (P, 2) polygon or a per-link (N_LINKS, P, 2) array.
# LINK_SHAPE_COORDS = "proximal_meters":
#   points are literal (s, e) local coordinates for the proximal link, then
#   scaled per link by LINK_SHAPE_SCALES.
LINK_SHAPE_COORDS = "proximal_meters"
LINK_SHAPE_SCALES = _g
LINK_SHAPE_HALF_WIDTHS = 0.5 * 0.018 * _g             # m, visual half-width per link
LINK_SHAPE_POINTS = np.array([
    [0.00, 0.00],
    [0.0175, -0.03835],
    [0.03944, -0.0366],
    [0.04295, 0.00],
    [0.03944, 0.0366],
    [0.0175, 0.03835],
], dtype=float)
# Cable spacing: left/right cables sit symmetrically at ±e from the link axis,
# so the full cable-to-cable distance is 2*e. Set the end values and linearly
# interpolate along the chain's arc length (not link index, which would
# front-load the taper when link lengths shrink geometrically). Override
# CABLE_ECCENTRICITY directly if you have per-link data.
CABLE_DISTANCE_PROXIMAL = 0.06396                     # m, at the base guide (link 0, s=0)
CABLE_DISTANCE_DISTAL   = 0.00459                     # m, at the tip anchor (link N-1, s=L[-1])
_guide_s = np.concatenate([[0.0], np.cumsum(LINK_LENGTHS)[:-1]])  # arc length at each link's proximal guide
_total_s = float(np.sum(LINK_LENGTHS))                            # arc length to the tip anchor
CABLE_ECCENTRICITY = 0.5 * (
    CABLE_DISTANCE_PROXIMAL
    + (CABLE_DISTANCE_DISTAL - CABLE_DISTANCE_PROXIMAL) * (_guide_s / _total_s)
)
CABLE_ECCENTRICITY_TIP = 0.5 * CABLE_DISTANCE_DISTAL              # m, at the tip anchor (s=s_total)


# ===== joint limits and damping =====
JOINT_ANGLE_LIMIT_DEG = 30.0                          # symmetric ± in degrees
DAMPING_ALPHA = 0.05                                  # Rayleigh: D = alpha * K
LIMIT_PENALTY_RATIO = 30.0                            # k_stop = ratio * max(k_spring)
LIMIT_SMOOTHING_RAD = 1e-2                            # smooth the max(.,0) kink

# Including the Coriolis/centrifugal term adds an O(n^3) AD graph that makes
# XLA compilation explode at large n. For a heavily damped, low-speed
# tendon-driven chain it's negligible — leave False unless you can show
# otherwise. At n=5 you can flip it on without pain.
INCLUDE_CORIOLIS = False


# ===== cable routing =====
# Motor exit point sits this far behind the base so segment-0 has non-zero length
# at theta = 0 (otherwise the cable-length gradient is singular at the rest pose).
MOTOR_OFFSET = 0.03                                   # meters


# ===== simulation horizon and output =====
T_END = 8.0                                           # seconds of simulated time
N_FRAMES = 300                                        # animation / save_at frames


# ===== solver settings =====
# Tolerances are loose because the joint-limit smoothing (LIMIT_SMOOTHING_RAD
# above) already injects ~1% error in the penalty zone; tightening RTOL past
# that wastes CPU chasing precision the model doesn't have. With Radau and
# these tols, the n=25 / 8 s sim runs in ~10 s; tighten to 1e-3/1e-6 only if
# you suspect a real accuracy problem.
RTOL = 1e-2
ATOL = 1e-4
MAX_STEPS = 5_000_000


# ===== tension schedules =====
# Functions of time t (seconds). Must be jnp-compatible (use jnp.where, not if).
# T_L, T_R >= 0 (cables can only pull). Add as many phases as you like.

def tension_left(t):
    """Ramp to 3 N over 1 s, hold until 3.5 s, release linearly by 4.0 s."""
    return jnp.where(
        t < 1.0, 3.0 * t,
        jnp.where(t < 3.5, 3.0, jnp.maximum(0.0, 3.0 - 6.0 * (t - 3.5))),
    )


def tension_right(t):
    """Antagonistic half-sine pulse between 5 s and 7 s."""
    return jnp.where(
        (t > 5.0) & (t < 7.0),
        2.5 * jnp.sin(jnp.pi * (t - 5.0) / 2.0),
        0.0,
    )
