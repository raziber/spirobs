# Simulation

Planar dynamic simulation of a tendon-driven serial chain with torsional joint
springs and hard joint limits. Two cables (left + right) route through every
link and anchor at the tip; the joints have leaf-spring restoring torques and
mild Rayleigh damping.

## Files

- `model.py` — kinematics, mass matrix, Coriolis, cable geometry, RHS factory.
  All pure functions are JAX-traceable; cable torques are assembled from routing
  segment Jacobians, with optional capstan friction at guide bends.
- `simulate.py` — configured parameter set, tension schedule, integration
  via Numba/LSODA by default, and matplotlib animation.
- `requirements.txt` — `jax`, `diffrax`, `numpy`, `scipy`, `matplotlib`,
  `pillow`, and `numba`.

## Conventions

- Planar 2D. Base fixed at the origin with zero orientation.
- `n` moving links indexed `0..n-1`. Generalized coordinates are relative joint
  angles `theta_i`; rest pose is `theta = 0` (straight chain along +x).
- Cable routing is `(n+1, 2)`: row 0 in the world frame; row `i` in link `i-1`'s
  frame, as `(s_along, e_perp)`. Last row is the anchor.
- Geometric scaling is controlled by `gamma`: link length, width, and leaf
  thickness all multiply by `gamma` per link, so mass scales as `gamma^3` and
  joint stiffness `k_i = E b_i h_i^3 / (12 L_{s,i})` also scales as `gamma^3`.
- Link outlines are configured in `config.py` with `LINK_SHAPE_POINTS`. The
  default uses proximal-link meter coordinates and scales them by
  `LINK_SHAPE_SCALES = _g`. Use `"meters"` for literal unscaled vertices, or
  `"normalized"` for `(s / link_length, e / half_width)` coordinates.
- A tabletop cylinder can be enabled with `OBJECT_ENABLED`. It is simulated as
  a disk in the x-y plane, with table friction, polygon-circle contact against
  the scaled link outlines, and tangential friction at link contacts.
- With `SELF_CONTACT_ENABLED`, every non-neighboring pair of convex link
  polygons is checked using the separating axis theorem (SAT). Penalty normal
  forces, damping, and tangential friction prevent links from passing through
  one another; directly connected neighbors are excluded.

## Equations of motion

`M(theta) thetaddot + h(theta, thetadot) + K (theta - theta_rest) + D thetadot
+ tau_limit(theta) = tau_cable_L(theta, T_L) + tau_cable_R(theta, T_R)
+ tau_self_contact(theta, thetadot)`

`h` is the Coriolis/centrifugal bias from the Lagrangian (computed via
`jax.jacfwd` on the mass matrix). Cable torques come from virtual work on each
cable segment. At each guide, the motor-side tension is propagated by the
direction-aware capstan factor `exp(gamma * mu * wrap_angle)`. The direction is
inferred from `L_dot = grad(L) dot thetadot`: `gamma > 0` for pay-out toward the
tip and `gamma < 0` for reel-in toward the base. A `tanh` transition with scale
`CABLE_FRICTION_VELOCITY_SCALE` avoids a discontinuity at zero speed. Hard stops
are a quadratic penalty with `k_stop = LIMIT_PENALTY_RATIO * k_spring`.
After integration, every saved pose is checked against
`SELF_CONTACT_MAX_PENETRATION`; output is rejected instead of rendered if the
configured tolerance is exceeded.
Quasi-static output is also rejected if any frame exceeds
`STATIC_MAX_TORQUE_RESIDUAL`; a root-finder warning alone is not treated as an
accepted equilibrium.

## Running

```
pip install -r requirements.txt
python simulate.py
```

The default run saves `simulation.gif` and retains the coupled robot-object
dynamics. With self-contact enabled, the default path uses MuJoCo's implicit
rigid-contact solver. The configured link polygons are extruded into thin convex
meshes, directly connected neighbors are excluded, and the original cable
torque law is applied at every physics step. This avoids the artificial
high-frequency modes and rejected Jacobian steps caused by penalty self-contact.
Every saved pose is still checked by the independent SAT penetration validator.

Use `--show` to open an interactive matplotlib window, or `--no-gif` to skip GIF
output. The legacy compiled Numba + SciPy solvers remain available explicitly
with `--bdf`, `--radau`, `--lsoda`, `--dop853`, or `--rk45`. The pure NumPy +
SciPy dynamic path is available with `--numpy`; JAX-backed paths are available
with `--diffrax` or `--scipy-jax`.

For a quick calculation without rendering:

```
python simulate.py --no-gif
```

`--numba` can be passed explicitly but is already the default dispatcher; with
self-contact it selects the MuJoCo backend unless a legacy SciPy solver flag is
also supplied.
`--static` must be requested explicitly and omits cylinder dynamics.
Explicit solver experiments are still available with flags such as
`--numba --lsoda`, `--numba --bdf`, or `--numba --dop853`. `--jax-fixed` is an
experimental compiled RK4 preview path; it is intentionally guarded because the
default 25-link contact model is stiff enough for fixed-step explicit
integration to become unstable.

## Build-up checks (do these before trusting the full sim)

1. Set tensions to zero, release from a non-zero pose, confirm decay to
   `theta = 0` with natural frequencies near `sqrt(k_i / Iz_i)`.
2. Push into a joint limit with initial velocity; verify clean bounce-back, no
   blow-up. If it rings, raise `damping_alpha` or lower `k_stop`.
3. Hold `T_L` constant and confirm the steady-state pose satisfies
   `K theta = -T_L grad L_L(theta)` (solved separately with `scipy.optimize.fsolve`).
4. Apply equal `T_L = T_R`; the chain should stay symmetric at `theta = 0`.

## Known limitations / next steps

- Cable friction includes direction-dependent kinetic capstan behavior. It does
  not model static stiction or retain friction history at zero cable speed; in
  `--static` mode the kinetic capstan contribution is therefore neutral.
- The default backend uses regularized rigid contact. `MUJOCO_TIMESTEP` and the
  contact solver parameters in `mujoco_backend.py` are jointly calibrated to
  satisfy `SELF_CONTACT_MAX_PENETRATION`; loosening them requires rerunning the
  full validator.
- Cable tension is the input; slack handling is unnecessary because `T >= 0` is
  assumed by the caller.
- No gravity on the arm; tabletop gravity is only used for cylinder friction.
- Slender-rod inertia approximation per link; refine if needed.
