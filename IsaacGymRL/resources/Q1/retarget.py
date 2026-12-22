"""Recompute Q1 stand-up keyframes from the K1 stand-up YAML and collision models."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import yaml


ROOT = Path(__file__).resolve().parents[2]
K1 = ROOT / "resources/K1/K1_locomotion_all_joints_mesh.urdf"
Q1 = ROOT / "resources/Q1/urdf/q1_v3.urdf"


class Robot:
    def __init__(self, path):
        tree = ET.parse(path)
        for tag in tree.findall("mujoco"):
            tree.getroot().remove(tag)
        compiler = ET.SubElement(ET.SubElement(tree.getroot(), "mujoco"), "compiler")
        compiler.attrib.update(strippath="false", balanceinertia="true", fusestatic="false")
        for body in tree.findall("link"):
            for visual in body.findall("visual"):
                body.remove(visual)
            for i, geometry in enumerate(body.findall("collision")):
                geometry.set("name", f"{body.get('name')}:{i}")
        for mesh in tree.findall(".//mesh"):
            mesh.set("filename", str((path.parent / mesh.get("filename")).resolve()))
        self.model = m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
        self.data = mj.MjData(m)
        self.shapes = []
        for i in range(m.ngeom):
            kind = m.geom_type[i]
            if kind == mj.mjtGeom.mjGEOM_MESH:
                mesh = m.geom_dataid[i]
                a = m.mesh_vertadr[mesh]
                points = m.mesh_vert[a:a + m.mesh_vertnum[mesh]]
                vertices = points[ConvexHull(points).vertices].astype(float)
                support = lambda v, points=vertices: (points @ v).min()
            elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
                radius, half, _ = m.geom_size[i]
                support = lambda v, r=radius, h=half: -r * np.hypot(*v[:2]) - h * abs(v[2])
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                support = lambda v, size=m.geom_size[i]: -np.abs(v) @ size
            else:
                raise ValueError(m.geom(i).name)
            self.shapes.append((m.geom(i).name.split(":")[0], support))

    def heights(self, pose, pitch):
        """Return each collision link's lowest point relative to the floating base."""
        d = self.data
        d.qpos[:] = pose
        mj.mj_fwdPosition(self.model, d)
        up = np.array([-np.sin(pitch), 0., np.cos(pitch)])
        heights = {}
        for i, (link, support) in enumerate(self.shapes):
            low = up @ d.geom_xpos[i] + support(up @ d.geom_xmat[i].reshape(3, 3))
            if link.endswith("shoulder_yaw_link") and self.model.geom(i).name.endswith(":1"):
                # Distal cylinder at the end of the upper arm.
                heights[link.replace("shoulder_yaw", "elbow_support")] = low
            heights[link] = min(heights.get(link, np.inf), low)
        return heights


def rot(axis, angle):
    return Rotation.from_euler(axis, angle).as_matrix()


def limb_axes(x, q1):
    hp, hr, hy, knee, ap, ar, sp, sr, sy, elbow = x
    # Q1 hip pitch is inclined 20 degrees. K1's neutral upper arm points
    # sideways, whereas Q1's points down and its forearm points forward.
    tilt, cant = (-0.34907, 0.087266) if q1 else (0., 0.)
    thigh = rot("x", tilt) @ rot("y", hp) @ rot("x", hr - tilt) @ rot("z", hy)
    shin = thigh @ rot("y", knee)
    foot = shin @ rot("y", ap) @ rot("x", ar)
    shoulder = rot("x", cant) @ rot("y", sp) @ rot("x", sr - cant)
    if q1:
        upper = shoulder @ rot("z", sy)
        arm, forearm = -upper[:, 2], (upper @ rot("y", elbow))[:, 0]
    else:
        upper = shoulder @ rot("y", sy)
        arm, forearm = upper[:, 1], (upper @ rot("z", elbow))[:, 1]
    return np.concatenate((thigh[:, 2], shin[:, 2], foot[:, 2], foot[:, 0], arm, forearm))


def symmetric_pose(x):
    leg, arm = x[:6], x[6:]
    return np.r_[leg, leg * [1, -1, -1, 1, 1, -1], 0., 0., arm, arm * [1, -1, -1, 1]]


def gaps(heights, names):
    return np.array([heights[side + "_" + name + "_link"] - min(heights.values())
                     for name in names for side in ("left", "right")])


# One-based keyframe numbers, from the flat-ground replay in measure_k1.py.
SUPPORT = {"front": {2: "hand", 3: "hand", 4: "hand"},
           "back": {3: "hand", 4: "elbow", 5: "hand"}}
NODES = 32
LIMBS = np.r_[0:6, 14:18]
LINKS = {"hand": "wrist_yaw", "elbow": "elbow_support"}


def contact_error(heights, support):
    return gaps(heights, ["ankle_roll"] + [LINKS[key] for key in support])


def constraint(h, support):
    floor = h["left_ankle_roll_link"]
    error = [h["right_ankle_roll_link"] - floor]
    error.extend(h[side + "_" + LINKS[key] + "_link"] - floor
                 for key in support for side in ("left", "right"))
    error.append(min(0., min(h.values()) - floor))
    return np.array(error)


def fit(robot, pose, pitch, support, free_hand_height):
    source = np.r_[pose[10:16], pose[2:6]]
    goal = limb_axes(source, False)
    guess = source.copy()
    guess[[7, 9]] += np.pi / 2
    guess[8] *= -1
    lo, hi = robot.model.jnt_range[LIMBS].T
    guess = guess.clip(lo, hi)

    def residual(x):
        h = robot.heights(symmetric_pose(x), pitch)
        hand = gaps(h, ["wrist_yaw"]) - free_hand_height
        return np.r_[limb_axes(x, True) - goal, .25 * (x - guess),
                     500 * constraint(h, support), 5 * hand, 50 * min(0., h["head_link"] - h["left_ankle_roll_link"] - .01)]

    seeds = [guess]
    if pitch < 0 and "hand" in support:
        # Start with the elbows flexed to avoid the shoulder-roll limit.
        seeds.append(np.array([-.9, 0., 0., 2., -.2, 0., -.3, 2.6, -1.45, .7]))
    solution = min((least_squares(residual, x, bounds=(lo, hi), max_nfev=150)
                    for x in seeds), key=lambda result: result.cost)
    return symmetric_pose(solution.x).round(6)


def segment_support(direction, frame, alpha):
    start = SUPPORT[direction].get(frame - 1)
    end = SUPPORT[direction].get(frame)
    if not (start and end):
        return []
    if start == end:
        return [start]
    # The elbow takes over early in 3->4 and releases late in 4->5.
    switch = .25 if start == "hand" else .875
    if alpha == switch:
        return [start, end]
    return [start if alpha < switch else end]


def interpolate(robot, direction, frame, a, b):
    path = np.linspace(a, b, NODES + 1)
    lo, hi = robot.model.jnt_range[LIMBS].T
    # Project the linear path onto the ground constraints. Smooth neighbouring
    # joint targets and re-project without moving either endpoint.
    for iteration in range(5 if segment_support(direction, frame, .5) else 1):
        for i in range(1, NODES):
            support = segment_support(direction, frame, i / NODES)
            guess = ((path[i-1] + path[i+1]) / 2)[LIMBS] if iteration else path[i, LIMBS]

            def residual(x):
                h = robot.heights(symmetric_pose(x), path[i, -2])
                return np.r_[x - guess, 500 * constraint(h, support)]

            if support or np.max(np.abs(residual(guess))) > .05:
                guess = least_squares(residual, guess.clip(lo, hi), bounds=(lo, hi), max_nfev=40).x
            path[i, :22] = symmetric_pose(guess)
            path[i, -1] = -min(robot.heights(path[i, :22], path[i, -2]).values())
    return path.round(6)


def generate():
    k1, q1 = Robot(K1), Robot(Q1)
    baseline = yaml.safe_load((ROOT / "envs/K1_Stand_Up.yaml").read_text())
    for direction in ("front", "back"):
        ref = baseline["commands"]["ref_pose_" + direction]
        frames, heights = [], []
        for frame, (pose, (_, pitch)) in enumerate(zip(ref["poses"], ref["torso"]), 1):
            key = SUPPORT[direction].get(frame)
            support = [key] if key else []
            old = k1.heights(pose, pitch)
            hand = gaps(old, ["hand"]) * .82 if key != "hand" else 0.
            if frame == len(ref["poses"]):
                result = symmetric_pose(np.array([-.22, -.02, -.02, .50, -.28, 0., 0., .18, 0., 1.4]))
            else:
                result = fit(q1, pose, pitch, support, hand)
            h = q1.heights(result, pitch)
            err = contact_error(h, support)
            print(direction, frame, key, "height", round(-min(h.values()), 4),
                  "gaps (mm)", np.round(err * 1000, 2))
            frames.append(result.tolist())
            heights.append(round(-min(h.values()), 6))
        ref.update(poses=frames, min_height=heights)
        yield direction, ref


def save():
    import json
    import re

    robot = Robot(Q1)
    cfg = ROOT / "envs/Q1_Stand_Up.yaml"
    before, _, rest = cfg.read_text().partition("  # BEGIN retarget.py")
    after = rest.split("  # END retarget.py")[1]
    lines = ["  # BEGIN retarget.py", "  support_path: resources/Q1/support.csv"]
    rows = []
    for index, (direction, ref) in enumerate(generate()):
        lines.append("  ref_pose_" + direction + ":")
        for name, values in ref.items():
            if isinstance(values[0], list):
                lines.append(f"    {name}:")
                lines.extend("      - " + json.dumps(row) for row in values)
            else:
                lines.append(f"    {name}: " + json.dumps(values))
        poses = np.c_[ref["poses"], ref["torso"], ref["min_height"]]
        for frame in range(2, len(poses) + 1):
            path = interpolate(robot, direction, frame, *poses[frame-2:frame])
            worst = 0.
            for i, pose in enumerate(path):
                modes = segment_support(direction, frame, i / NODES)
                if i in (0, NODES):
                    support = SUPPORT[direction].get(frame - (i == 0))
                    modes = [support] if support else []
                rows.append([index, frame, i, *pose[LIMBS], pose[-1], int("hand" in modes), int("elbow" in modes)])
                for t in np.arange(0., 1., .1) if i < NODES else [0.]:
                    v = pose if not t else (1-t) * pose + t * path[i+1]
                    h = robot.heights(v[:22], v[-2])
                    keys = segment_support(direction, frame, (i+t) / NODES) if t else modes
                    worst = max(worst, abs(min(h.values()) + v[-1]), max(contact_error(h, keys)))
            velocity = np.abs(np.diff(path[:, :22], axis=0)) * NODES * 2 / ref["time"][frame-1]
            print(f"{direction} {frame-1}->{frame}  max gap {1000*worst:.3f} mm  peak {velocity.max():.2f} rad/s")
            if worst > .002 or np.any(velocity > 32):
                raise ValueError("Check the contact and velocity constraints before writing the reference")
    lines.append("  # END retarget.py")
    np.savetxt(Q1.parents[1] / "support.csv", rows, delimiter=",", fmt=["%d"] * 3 + ["%.6f"] * 11 + ["%d"] * 2,
               header="direction,frame,node,hip_pitch,hip_roll,hip_yaw,knee,ankle_pitch,ankle_roll,shoulder_pitch,shoulder_roll,shoulder_yaw,elbow,pelvis_z,hand,elbow_support")
    # PyYAML 1.1 treats a bare mantissa such as 7e-06 as a string.
    block = re.sub(r"(?<![.0-9])([0-9]+)e-", r"\1.0e-", "\n".join(lines))
    cfg.write_text(before + block + after)


if __name__ == "__main__":
    save()
