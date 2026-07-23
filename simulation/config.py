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
CABLE_LINK_FRICTION_COEFF = 0.10                      # cable/link guide capstan friction
# Smooths the capstan direction switch around zero cable speed. Positive cable
# length rate means pay-out toward the tip; negative means reel-in toward the
# base. Smaller values approach sign(L_dot), but can make the ODE chatter.
CABLE_FRICTION_VELOCITY_SCALE = 1e-3                  # m/s


# ===== simulation horizon and output =====
T_END = 8.0                                           # seconds of simulated time
N_FRAMES = 300                                        # animation / save_at frames


# ===== object and contact =====
# A tabletop cylinder is simulated in the x-y plane as a disk with planar
# translation. The "table" friction is Coulomb-like and smoothed near zero speed
# so the ODE solver does not chatter around rest.
OBJECT_ENABLED = True
OBJECT_RADIUS = 0.01                                 # m
OBJECT_MASS = 0.055                                   # kg
OBJECT_INITIAL_POSITION = np.array([0.33, -0.050])     # m, world x-y
OBJECT_INITIAL_VELOCITY = np.array([0.080, 0.000])    # m/s, for friction demo

GRAVITY = 9.81                                        # m/s^2
TABLE_FRICTION_COEFF = 0.45                           # cylinder/table
FRICTION_SPEED_SMOOTHING = 1e-2                       # m/s

CONTACT_STIFFNESS = 300.0                             # N/m penalty stiffness
CONTACT_DAMPING = 0.25                                # N*s/m normal damping
LINK_OBJECT_FRICTION_COEFF = 0.35                     # cylinder/link

# Link-link self-contact. Directly connected neighbors are excluded because
# they share a joint; every other convex link-polygon pair is collision-tested.
SELF_CONTACT_ENABLED = True
SELF_CONTACT_STIFFNESS = 3000.0                        # N/m penalty stiffness
SELF_CONTACT_DAMPING = 1.0                             # N*s/m normal damping
SELF_CONTACT_FRICTION_COEFF = 0.25
SELF_CONTACT_SPEED_SMOOTHING = 1e-2                    # m/s
SELF_CONTACT_AXIS_SMOOTHING = 5e-4                     # m, blend nearly tied SAT axes
SELF_CONTACT_SUPPORT_SMOOTHING = 2e-4                  # m, blend support vertices
SELF_CONTACT_MIN_LINK_SEPARATION = 2
SELF_CONTACT_MAX_PENETRATION = 1e-3                    # m; reject output above this
# Absolute equilibrium gate, about 6% of the default peak proximal cable torque
# (5 N * 0.032 m). Tighten only after improving the nonsmooth contact solver.
STATIC_MAX_TORQUE_RESIDUAL = 1e-2                      # N*m; reject unconverged poses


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

# Phase boundaries for the pack -> reach -> wrap -> grasp actuation profile.
PACKING_END = 1.5
REACHING_END = 5.5
WRAPPING_END = 7.0
GRASPING_END = T_END

F1_HOLD_TENSION = 3.0
F2_HOLD_TENSION = 4.0
F2_GRASP_TENSION = 5.0
F2_PULL_END = 5.0

# Rounded ramp corners avoid derivative jumps in the prescribed input. This
# keeps the same phase targets as the graph while giving adaptive solvers a
# much smoother forcing function to track.
SMOOTH_ACTUATION = True

# Maximum RK4 step used by the compiled JAX fixed-step preview path.
JAX_FIXED_DT = 2e-3

# Maximum step for the compiled Numba contact integrator. Unlike solve_ivp,
# this path never stalls rebuilding numerical Jacobians at contact switches.
# Production output should agree with a half-step run within the required
# trajectory tolerance.
NUMBA_CONTACT_DT = 5e-5
NUMBA_CONTACT_PROJECTION_TOL = 2e-5                 # m
NUMBA_CONTACT_PROJECTION_ITERS = 8
NUMBA_IMPLICIT_SUBSTEPS_PER_FRAME = 8
MUJOCO_TIMESTEP = 2e-4


def _ramp(t, t0, t1, y0, y1):
    progress = jnp.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    if SMOOTH_ACTUATION:
        progress = progress * progress * (3.0 - 2.0 * progress)
    return y0 + progress * (y1 - y0)


def tension_left(t):
    """F1: ramp during packing, hold through reaching, release during wrapping."""
    return jnp.where(
        t < PACKING_END,
        _ramp(t, 0.0, PACKING_END, 0.0, F1_HOLD_TENSION),
        jnp.where(
            t < REACHING_END,
            F1_HOLD_TENSION,
            jnp.where(
                t < WRAPPING_END,
                _ramp(t, REACHING_END, WRAPPING_END, F1_HOLD_TENSION, 0.0),
                0.0,
            ),
        ),
    )


def tension_right(t):
    """F2: idle during packing, ramp slowly, hold, then grasp harder."""
    return jnp.where(
        t < PACKING_END,
        0.0,
        jnp.where(
            t < F2_PULL_END,
            _ramp(t, PACKING_END, F2_PULL_END, 0.0, F2_HOLD_TENSION),
            jnp.where(
                t < WRAPPING_END,
                F2_HOLD_TENSION,
                _ramp(t, WRAPPING_END, GRASPING_END, F2_HOLD_TENSION, F2_GRASP_TENSION),
            ),
        ),
    )
