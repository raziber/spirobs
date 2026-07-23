"""Fast rigid-contact backend for the planar tendon chain."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def _numbers(values) -> str:
    return " ".join(f"{float(value):.12g}" for value in values)


def _mesh_xml(name: str, polygon: np.ndarray, half_depth: float) -> str:
    count = len(polygon)
    vertices = np.vstack([
        np.column_stack([polygon, np.full(count, -half_depth)]),
        np.column_stack([polygon, np.full(count, half_depth)]),
    ])
    faces: list[tuple[int, int, int]] = []
    for i in range(1, count - 1):
        faces.append((0, i + 1, i))
        faces.append((count, count + i, count + i + 1))
    for i in range(count):
        j = (i + 1) % count
        faces.append((i, j, count + j))
        faces.append((i, count + j, count + i))
    return (
        f'<mesh name="{name}" vertex="{_numbers(vertices.ravel())}" '
        f'face="{" ".join(str(index) for face in faces for index in face)}"/>'
    )


def build_model_xml(params, config, local_vertices: np.ndarray, timestep: float) -> str:
    n = params.n
    lengths = np.asarray(params.L, dtype=float)
    masses = np.asarray(params.m, dtype=float)
    com = np.asarray(params.r, dtype=float)
    inertia = np.asarray(params.Iz, dtype=float)
    stiffness = np.asarray(params.k_spring, dtype=float)
    theta_min = np.asarray(params.theta_min, dtype=float)
    theta_max = np.asarray(params.theta_max, dtype=float)

    lines = [
        '<mujoco model="spirobs">',
        '  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>',
        '  <size memory="64M"/>',
        (
            f'  <option timestep="{timestep:.12g}" gravity="0 0 0" '
            'integrator="implicitfast" solver="Newton" iterations="100" '
            'noslip_iterations="10" cone="elliptic">'
        ),
        '    <flag refsafe="disable"/>',
        '  </option>',
        '  <asset>',
    ]
    for i in range(n):
        lines.append("    " + _mesh_xml(f"link_mesh_{i}", local_vertices[i], 0.0015))
    lines.extend(['  </asset>', '  <worldbody>'])

    indent = "    "
    for i in range(n):
        position = "0 0 0" if i == 0 else f"{lengths[i - 1]:.12g} 0 0"
        lines.append(f'{indent}<body name="link_{i}" pos="{position}">')
        lines.append(
            f'{indent}  <joint name="joint_{i}" type="hinge" axis="0 0 1" '
            f'range="{theta_min[i]:.12g} {theta_max[i]:.12g}" '
            f'stiffness="{stiffness[i]:.12g}" '
            f'damping="{float(params.damping_alpha) * stiffness[i]:.12g}"/>'
        )
        iz = max(inertia[i], 1e-14)
        lines.append(
            f'{indent}  <inertial pos="{com[i]:.12g} 0 0" mass="{masses[i]:.12g}" '
            f'diaginertia="{0.1 * iz:.12g} {iz:.12g} {iz:.12g}"/>'
        )
        lines.append(
            f'{indent}  <geom name="link_geom_{i}" type="mesh" mesh="link_mesh_{i}" '
            f'friction="{float(config.SELF_CONTACT_FRICTION_COEFF):.12g} 0.005 0.0001" '
            'solref="0.0003 1" solimp="0.999 0.999 0.001"/>'
        )
        indent += "  "
    for _ in range(n):
        indent = indent[:-2]
        lines.append(f"{indent}</body>")

    if config.OBJECT_ENABLED:
        x, y = np.asarray(config.OBJECT_INITIAL_POSITION, dtype=float)
        lines.extend([
            f'    <body name="object" pos="{x:.12g} {y:.12g} 0">',
            '      <joint name="object_x" type="slide" axis="1 0 0"/>',
            '      <joint name="object_y" type="slide" axis="0 1 0"/>',
            (
                f'      <inertial pos="0 0 0" mass="{float(config.OBJECT_MASS):.12g}" '
                f'diaginertia="{float(config.OBJECT_MASS) * float(config.OBJECT_RADIUS) ** 2 / 4:.12g} '
                f'{float(config.OBJECT_MASS) * float(config.OBJECT_RADIUS) ** 2 / 4:.12g} '
                f'{float(config.OBJECT_MASS) * float(config.OBJECT_RADIUS) ** 2 / 2:.12g}"/>'
            ),
            (
                f'      <geom name="object_geom" type="cylinder" '
                f'size="{float(config.OBJECT_RADIUS):.12g} 0.003" '
                f'priority="1" '
                f'friction="{float(config.LINK_OBJECT_FRICTION_COEFF):.12g} 0.005 0.0001" '
                'solref="0.0003 1" solimp="0.999 0.999 0.001"/>'
            ),
            '    </body>',
        ])
    lines.extend(['  </worldbody>', '  <contact>'])
    min_separation = int(config.SELF_CONTACT_MIN_LINK_SEPARATION)
    for i in range(n):
        for j in range(i + 1, min(i + min_separation, n)):
            lines.append(f'    <exclude body1="link_{i}" body2="link_{j}"/>')
    lines.extend(['  </contact>', '</mujoco>'])
    return "\n".join(lines)


def run_mujoco(
    params,
    config,
    local_vertices,
    cable_torque,
    tension_left,
    tension_right,
    t_end: float,
    n_frames: int,
    max_timestep: float,
):
    import mujoco

    frame_dt = t_end / max(n_frames - 1, 1)
    substeps_per_frame = max(1, int(np.ceil(frame_dt / max_timestep)))
    timestep = frame_dt / substeps_per_frame
    xml = build_model_xml(params, config, local_vertices, timestep)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    n = params.n
    state_size = 2 * n + (4 if config.OBJECT_ENABLED else 0)
    output = np.empty((n_frames, state_size))
    output[0] = 0.0
    if config.OBJECT_ENABLED:
        data.qvel[n:n + 2] = np.asarray(config.OBJECT_INITIAL_VELOCITY, dtype=float)
        output[0, 2 * n:2 * n + 2] = np.asarray(config.OBJECT_INITIAL_POSITION, dtype=float)
        output[0, 2 * n + 2:2 * n + 4] = data.qvel[n:n + 2]

    total_steps = substeps_per_frame * max(n_frames - 1, 0)
    step_times = timestep * np.arange(total_steps, dtype=float)
    left_values = np.asarray(tension_left(step_times), dtype=float)
    right_values = np.asarray(tension_right(step_times), dtype=float)
    step_index = 0
    max_contacts = 0
    for frame_i in range(1, n_frames):
        for _ in range(substeps_per_frame):
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[:n] = cable_torque(
                data.qpos[:n], data.qvel[:n],
                left_values[step_index], right_values[step_index],
            )
            if config.OBJECT_ENABLED:
                velocity = data.qvel[n:n + 2]
                speed = float(np.linalg.norm(velocity))
                denom = np.sqrt(
                    speed * speed + float(config.FRICTION_SPEED_SMOOTHING) ** 2
                )
                data.qfrc_applied[n:n + 2] = (
                    -float(config.TABLE_FRICTION_COEFF)
                    * float(config.OBJECT_MASS)
                    * float(config.GRAVITY)
                    * velocity / denom
                )
            mujoco.mj_step(model, data)
            max_contacts = max(max_contacts, int(data.ncon))
            step_index += 1
        output[frame_i, :n] = data.qpos[:n]
        output[frame_i, n:2 * n] = data.qvel[:n]
        if config.OBJECT_ENABLED:
            output[frame_i, 2 * n:2 * n + 2] = (
                np.asarray(config.OBJECT_INITIAL_POSITION) + data.qpos[n:n + 2]
            )
            output[frame_i, 2 * n + 2:2 * n + 4] = data.qvel[n:n + 2]

    finite = bool(np.all(np.isfinite(output)))
    return SimpleNamespace(
        t=np.linspace(0.0, t_end, n_frames),
        y=output.T,
        success=finite,
        message=(
            f"mujoco implicitfast dt={timestep:g}, steps={total_steps}"
            if finite else "MuJoCo produced non-finite state"
        ),
        nfev=total_steps,
        njev=0,
        max_contacts=max_contacts,
    )
