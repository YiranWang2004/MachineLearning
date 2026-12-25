"""Build Q1 locomotion variants from the unmodified V3 model (Python 3.8+)."""
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent / "urdf"


def shift(origin, offset):
    xyz = map(float, origin.get("xyz").split())
    origin.set("xyz", " ".join(f"{v - delta:.10g}" for v, delta in zip(xyz, offset)))


def upper_body_collisions(robot):
    # Like K1, keep the fixed head and arms for their mass and visuals only.
    for link in robot.findall("link"):
        name = link.get("name")
        if name == "head_link" or any(part in name for part in ("shoulder", "elbow", "wrist")):
            for collision in link.findall("collision"):
                link.remove(collision)
            link[-1].tail = "\n  "

    # Bounds of Q1's five chest cylinders, in the torso frame.
    torso = robot.find("link[@name='torso_link']")
    *others, chest = torso.findall("collision")
    for collision in others:
        torso.remove(collision)
    chest.find("origin").set("xyz", "-0.014 0 0.10525")
    shape = chest.find("geometry/cylinder")
    shape.tag = "box"
    shape.attrib = {"size": "0.152 0.164 0.2005"}

    # K1's lower cylinder follows the pelvis on Q1, below both movable waist joints.
    pelvis = robot.find("link[@name='pelvis']")
    horizontal, vertical = pelvis.findall("collision")
    pelvis.remove(vertical)
    horizontal.tail = vertical.tail


def locomotion():
    tree = ET.parse(HERE / "q1_v3.urdf")
    robot = tree.getroot()
    joints = {joint.get("name"): joint for joint in robot.findall("joint")}
    # Anchor the floating base at the trunk like T1. Reverse each waist axis
    # so a positive policy angle still means a positive Q1 hardware angle.
    roll = joints["waist_roll_joint"]
    yaw = joints["waist_yaw_joint"]
    offset = list(map(float, roll.find("origin").get("xyz").split()))
    # Shift the pelvis frame to the roll pivot before inverting the edge.
    for origin in robot.findall("link[@name='pelvis']/*/origin"):
        shift(origin, offset)
    for joint in joints.values():
        if joint.find("parent").get("link") == "pelvis":
            shift(joint.find("origin"), offset)
    for joint, axis in [(yaw, "0 0 -1"), (roll, "-1 0 0")]:
        parent, child = joint.find("parent"), joint.find("child")
        p, c = parent.get("link"), child.get("link")
        parent.set("link", c)
        child.set("link", p)
        joint.find("axis").set("xyz", axis)
        robot.remove(joint)
    yaw.find("origin").set("xyz", "0 0 -0.041")
    robot.insert(1, yaw)
    robot.insert(2, roll)
    # Fix the arms in the Q1 stand pose without changing their inertial properties.
    for side, sign in (("left", 1), ("right", -1)):
        for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"):
            joint = joints[f"{side}_{part}_joint"]
            joint.set("type", "fixed")
            if part == "shoulder_roll":
                joint.find("origin").set("rpy", f"{sign * (0.18 - 0.087266):.6f} 0 0")
            elif part == "elbow":
                joint.find("origin").set("rpy", "0 1.4 0")
            for key in ("axis", "limit"):
                joint.remove(joint.find(key))
    upper_body_collisions(robot)
    return tree


def box_feet(tree, bias=0):
    # Both STLs within 1 mm of the floor span x=[-57.4,104.1], y=±32.9 mm.
    # K1's side bias is 15 mm on a 70 mm sole. Scale it with the sole width.
    for side in ("left", "right"):
        foot = tree.find(f"link[@name='{side}_ankle_roll_link']")
        collision = foot.find("collision")
        collision.find("origin").set("xyz", "0.0235 0 -0.032")
        geometry = collision.find("geometry")
        geometry.clear()
        ET.SubElement(geometry, "box", size="0.161 0.066 0.016")
        if bias:
            toe = ET.SubElement(foot, "collision")
            ET.SubElement(toe, "origin", xyz=f"0.099 {bias * 0.014} 0.002", rpy="0 0 0")
            ET.SubElement(ET.SubElement(toe, "geometry"), "box", size="0.01 0.005 0.01")


if __name__ == "__main__":
    for name, bias in (("Q1_locomotion", None), ("Q1_locomotion_feet_box", 0),
                       ("Ball_Q1_locomotion_feet_box_left_bias", 1),
                       ("Ball_Q1_locomotion_feet_box_right_bias", -1)):
        tree = locomotion()
        if bias is not None:
            box_feet(tree, bias)
        tree.write(HERE / (name + ".urdf"), encoding="utf-8", xml_declaration=True)
