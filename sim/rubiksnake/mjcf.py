"""MuJoCo model of the snake (section 3.2 of docs/training-environment.md).

Each wedge is a body with the exact prism as a convex mesh; body k+1 is a
child of body k, attached by a hinge on the shared square face. Every joint
has a position actuator with a torque limit. All physics values are made up
and live in `Physics`.

Default (shape reaching): wedge 0 is fixed in the world and gravity is off, so
only relative poses matter; lengths are in cells. `robot_physics()` gives the
"physics v2" of docs/continuous-control.md: real units (metres, kg, N m), a
floor with friction, gravity, a free base (the snake lies on the floor) and
servos with a realistic stall torque.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .kinematics import JOINT_BASE
from .sweep import WEDGE_VERTS


@dataclass
class Physics:
    timestep: float = 0.002        # s
    wedge_mass: float = 0.001      # per wedge (cell edge = 1 length unit, all units made up)
    kp: float = 200.0              # position gain per rad
    kv: float = 10.0               # damping of the actuator per rad/s
    armature: float = 0.01         # reflected rotor inertia of each servo
    torque_limit: float = 40.0     # turns the longer half of a stick within about 0.5 s
    twist_time: float = 0.4        # s, the target ramps over this time
    time_limit: float = 0.8        # s, after this the move counts as blocked
    tolerance: float = 0.05        # rad, joint counts as arrived
    hold_stiffness: float = 1e5    # extra spring holding the joints that are not being twisted
    hold_damping: float = 80.0
    max_drift: float = 0.05        # rad; a move that pushes another joint further counts as blocked
    friction: float = 0.0          # sliding friction between wedges (0 = frictionless)
    shrink: float = 0.002          # every wedge face is moved inward by this much: avoids contacts of touching faces
    margin: float = 0.0
    solref: tuple = (0.005, 1.0)  # stiff contacts (time constant, damping ratio)
    # Physics v2 (docs/continuous-control.md, section 3). Defaults keep the floating snake above.
    length_unit: float = 1.0       # length of a cell edge in model units (0.04 = 4 cm in metres)
    gravity: float = 0.0           # m/s^2 along -z
    floor: bool = False            # a ground plane at z = 0
    floor_friction: float = 0.5
    free_base: bool = False        # wedge 0 gets a free joint instead of being fixed in the world
    arena: float = 0.0             # half side of a square walled area around the origin (0 = no walls)
    wall_height: float = 0.15
    gap_walls: bool = False        # two movable wall halves (mocap bodies gapw0/1, 2.4 m long, 30 cm high), parked away
    obstacles: tuple = ()          # boxes on the floor: (x, y, half x, half y, height) each, m


def robot_physics(**overrides) -> Physics:
    """Assumed robot: 4 cm cells, 50 g per wedge, hobby servos with 1.5 N m stall torque.

    No extra holding spring: the joints that are not twisting are held only by
    their own servo (kp, kv, torque limit), so they can sag under load.
    """
    values = dict(
        length_unit=0.04, wedge_mass=0.05, gravity=9.81, floor=True, free_base=True,
        kp=30.0, kv=1.0, armature=5e-4, torque_limit=1.5,
        twist_time=0.5, time_limit=1.5, tolerance=0.05, hold_stiffness=0.0, hold_damping=0.0,
        max_drift=0.1, timestep=0.001, solref=(0.004, 1.0))
    values.update(overrides)
    return Physics(**values)


def _quat(m: np.ndarray) -> str:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, m.astype(float).ravel())
    return " ".join(f"{x:.12g}" for x in q)


def inset_wedge(clearance: float) -> np.ndarray:
    """Vertices of the wedge with every face moved inward by `clearance`.

    Scaling about the cell centre would not do: the sloped face passes through
    the centre and would stay where it is.
    """
    h = 0.5 - clearance
    lo = -h                                  # entry face y = -h and exit face z = -h
    top = -clearance * np.sqrt(2.0) + h      # slope y + z = -c*sqrt(2), at z = -h (and y = -h)
    return np.array([[-h, lo, top], [h, lo, top], [h, lo, lo],
                     [-h, lo, lo], [-h, top, lo], [h, top, lo]])


def build_mjcf(num_wedges: int = 24, physics: Physics | None = None) -> str:
    p = physics or Physics()
    u = p.length_unit
    verts = " ".join(f"{x:.6g}" for x in (u * inset_wedge(p.shrink)).ravel())
    condim = 3 if p.friction > 0 else 1
    base_quat = _quat(JOINT_BASE)
    body = []
    for k in range(num_wedges):
        indent = "  " * (k + 2)
        if k == 0:
            body.append(f'{indent}<body name="w0" pos="0 0 {u:.6g}">' if p.free_base else f'{indent}<body name="w0">')
            if p.free_base:
                body.append(f'{indent}  <freejoint name="base"/>')
        else:
            body.append(f'{indent}<body name="w{k}" pos="0 0 {-u:.6g}" quat="{base_quat}">')
            body.append(f'{indent}  <joint name="j{k - 1}" type="hinge" axis="0 1 0" '
                        f'armature="{p.armature}"/>')
        body.append(f'{indent}  <geom name="g{k}" type="mesh" mesh="wedge" mass="{p.wedge_mass}" '
                    f'contype="9" conaffinity="1" condim="{condim}" solref="{p.solref[0]} {p.solref[1]}" friction="{p.friction} 0 0" margin="{p.margin}" '
                    f'rgba="{0.15 if k % 2 == 0 else 0.9} 0.4 0.8 1"/>')
    for k in reversed(range(num_wedges)):
        body.append("  " * (k + 2) + "</body>")
    acts = "\n".join(
        f'    <position name="a{j}" joint="j{j}" kp="{p.kp}" kv="{p.kv}" '
        f'forcerange="{-p.torque_limit} {p.torque_limit}" forcelimited="true"/>'
        for j in range(num_wedges - 1))
    # Wedges: contype bit 8 touches the floor (conaffinity 8), wedge-wedge contacts use bit 1
    # (the executors switch them per move). The floor has no contype, so wedges never match it through bit 1.
    floor = (f'    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="8" condim="3" '
             f'friction="{p.floor_friction} 0.005 0.0001" solref="{p.solref[0]} {p.solref[1]}"/>\n') if p.floor else ""
    if p.floor and p.arena > 0:
        a, h, t = p.arena, p.wall_height / 2, 0.02
        for name, pos, size in (("wall_e", (a + t, 0, h), (t, a + 2 * t, h)), ("wall_w", (-a - t, 0, h), (t, a + 2 * t, h)),
                                ("wall_n", (0, a + t, h), (a + 2 * t, t, h)), ("wall_s", (0, -a - t, h), (a + 2 * t, t, h))):
            floor += (f'    <geom name="{name}" type="box" pos="{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}" '
                      f'size="{size[0]:.6g} {size[1]:.6g} {size[2]:.6g}" contype="0" conaffinity="8" condim="3" '
                      f'friction="{p.floor_friction} 0.005 0.0001" solref="{p.solref[0]} {p.solref[1]}" rgba="0.6 0.6 0.6 1"/>\n')
    if p.floor and p.gap_walls:
        for i in (0, 1):
            floor += (f'    <body name="gapw{i}" mocap="true" pos="{50 + 5 * i} 0 0.15">'
                      f'<geom name="box_gap{i}" type="box" size="1.2 0.025 0.15" contype="0" conaffinity="8" condim="3" '
                      f'friction="{p.floor_friction} 0.005 0.0001" solref="{p.solref[0]} {p.solref[1]}"/></body>\n')
    if p.floor:
        for i, (x, y, hx, hy, h) in enumerate(p.obstacles):
            floor += (f'    <geom name="box{i}" type="box" pos="{x:.6g} {y:.6g} {h / 2:.6g}" size="{hx:.6g} {hy:.6g} {h / 2:.6g}" '
                      f'contype="0" conaffinity="8" condim="3" friction="{p.floor_friction} 0.005 0.0001" '
                      f'solref="{p.solref[0]} {p.solref[1]}" rgba="0.8 0.6 0.2 1"/>\n')
    return f"""<mujoco model="rubiksnake">
  <option timestep="{p.timestep}" gravity="0 0 {-p.gravity}" integrator="implicitfast"/>
  <asset>
    <mesh name="wedge" vertex="{verts}"/>
  </asset>
  <worldbody>
{floor}{chr(10).join(body)}
  </worldbody>
  <actuator>
{acts}
  </actuator>
</mujoco>
"""


def build_model(num_wedges: int = 24, physics: Physics | None = None) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_mjcf(num_wedges, physics))
