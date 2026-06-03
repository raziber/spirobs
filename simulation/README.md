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

## Equations of motion

`M(theta) thetaddot + h(theta, thetadot) + K (theta - theta_rest) + D thetadot
+ tau_limit(theta) = tau_cable_L(theta, T_L) + tau_cable_R(theta, T_R)`

`h` is the Coriolis/centrifugal bias from the Lagrangian (computed via
`jax.jacfwd` on the mass matrix). Cable torques come from virtual work on each
cable segment. `CABLE_LINK_FRICTION_COEFF` attenuates the commanded motor-side
tension after each guide by the capstan factor `exp(-mu * wrap_angle)`, so
larger bends transmit less tension downstream. Hard stops are a quadratic penalty with
`k_stop = LIMIT_PENALTY_RATIO * k_spring`.

## Running

```
pip install -r requirements.txt
python simulate.py
```

The default run saves `simulation.gif` and uses the compiled Numba/LSODA path
for fast calculations. Use `--show` to also open an interactive matplotlib
window, or `--no-gif` to skip GIF output. The old pure NumPy + SciPy path is
available with `--numpy`; JAX-backed paths are available with `--diffrax` or
`--scipy-jax`.

For a quick calculation without rendering:

```
python simulate.py --no-gif
```

`--numba` can still be passed explicitly and uses the same force model as the
other dynamic paths, but compiles the RHS and routes through `odeint`/LSODA.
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

- Cable friction is capstan-style tension attenuation only; it does not yet
  switch direction based on tendon pay-in/pay-out velocity.
- Cable tension is the input; slack handling is unnecessary because `T >= 0` is
  assumed by the caller.
- No gravity on the arm; tabletop gravity is only used for cylinder friction.
- Slender-rod inertia approximation per link; refine if needed.
