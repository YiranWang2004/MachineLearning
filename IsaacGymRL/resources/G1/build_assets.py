"""Build the G1+ training URDFs from unitree_ros/robots/g1_description."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
from xml.dom import minidom
import xml.etree.ElementTree as ET

from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[3] / "unitree_ros" / "robots" / "g1_description"
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ACTIVE = ["waist_yaw_joint"] + [
    f"{side}_{joint}_joint" for side in ("left", "right") for joint in LEGS
]
POSE = {
    "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2,
    "left_elbow_joint": 1.28, "right_elbow_joint": 1.28,
}


def locomotion(source):
    robot = ET.parse(source / "g1_pl.urdf").getroot()
    robot.set("name", "G1Plus_locomotion")
    movable = robot.findall("joint[@type='revolute']")
    if len(movable) != 31 or not set(ACTIVE + list(POSE)) <= {j.get("name") for j in movable}:
        raise ValueError("Expected the 31-axis G1+ model")
    for joint in movable:
        name = joint.get("name")
        if name in ACTIVE:
            continue
        # URDF applies the axis rotation in the joint frame, after the origin rotation.
        if name in POSE:
            origin = joint.find("origin")
            initial = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy").split()])
            rotation = Rotation.from_rotvec([float(v) * POSE[name] for v in joint.find("axis").get("xyz").split()])
            origin.set("rpy", " ".join(f"{v:.12g}" for v in (initial * rotation).as_euler("xyz")))
        joint.set("type", "fixed")
        for tag in ("axis", "limit"):
            joint.remove(joint.find(tag))

    # Keep pelvis as the root and preserve the native positive waist yaw axis.
    index = list(robot).index(robot.find("link[@name='pelvis']")) + 1
    for tag in ("link", "joint"):
        element = robot.find(f"{tag}[@name='waist_yaw_{tag}']")
        robot.remove(element)
        robot.insert(index, element)
        index += 1
    if [j.get("name") for j in robot.findall("joint[@type='revolute']")] != ACTIVE:
        raise ValueError("Unexpected G1+ policy joint order")
    # Isaac Gym sorts sibling joints by name. T1 expects waist before both hips.
    robot.find("joint[@name='waist_yaw_joint']").set("name", "base_waist_yaw_joint")
    return robot


def collision(link, xyz, kind, **attributes):
    shape = ET.SubElement(link, "collision")
    ET.SubElement(shape, "origin", xyz=xyz, rpy="0 0 0")
    ET.SubElement(ET.SubElement(shape, "geometry"), kind, **attributes)


def set_collisions(robot, bias):
    for link in robot.findall("link"):
        name = link.get("name")
        if "_hip_" in name:
            continue
        if name.endswith("_knee_link"):
            link.find("collision/geometry/mesh").set("scale", "1 1 0.8")
            continue
        for shape in link.findall("collision"):
            link.remove(shape)
        if name == "pelvis":
            # pelvis_collision from g1_pl.xml.
            collision(link, "0 0 -0.08", "sphere", radius="0.07")
        elif name == "torso_link":
            # Bounds of torso_link_with_2dof_head.STL in the torso frame.
            collision(link, "0.0057 0 0.1626", "box", size="0.1592 0.232 0.3432")
        elif name.endswith("_ankle_roll_link"):
            if bias is None:
                collision(link, "0 0 0", "mesh", filename=link.find("visual/geometry/mesh").get("filename"))
            else:
                collision(link, "0.03825 0 -0.0177", "box", size="0.2081 0.0756 0.0354")
                if bias:
                    collision(link, f"0.1308 {bias} 0.01", "box", size="0.01 0.005 0.01")


def build(source, output):
    model = locomotion(source)
    (output / "meshes").mkdir(parents=True, exist_ok=True)
    for filename in {mesh.get("filename") for mesh in model.iter("mesh")}:
        shutil.copyfile(source / filename, output / filename)
    for filename, bias in (
        ("G1Plus_locomotion", None),
        ("G1Plus_locomotion_feet_box", 0),
        ("Ball_G1Plus_locomotion_feet_box_left_bias", 0.015),
        ("Ball_G1Plus_locomotion_feet_box_right_bias", -0.015),
    ):
        robot = deepcopy(model)
        set_collisions(robot, bias)
        for link in robot.findall("link"):
            for kind in ("visual", "collision"):
                for index, geom in enumerate(link.findall(kind)):
                    geom.set("name", f"{link.get('name')}_{kind}_{index}")
        # Reindent after editing. The Isaac Gym Python 3.8 environment lacks ET.indent.
        for node in robot.iter():
            node.text = node.tail = None
        xml = minidom.parseString(ET.tostring(robot)).toprettyxml(indent="  ")
        (output / (filename + ".urdf")).write_text(xml, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Unitree g1_description directory")
    args = parser.parse_args()
    build(args.source, HERE)
