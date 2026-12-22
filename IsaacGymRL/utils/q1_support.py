"""Load the contact-constrained reference without a runtime IK or MuJoCo dependency."""
import numpy as np


def load_support_path(commands):
    rows = np.loadtxt(commands["support_path"], delimiter=",", dtype=np.float32)
    refs = [commands["ref_pose_" + key] for key in ("front", "back")]
    frames = len(refs[0]["poses"])
    nodes = int(rows[:, 2].max()) + 1
    data = rows.reshape(2, frames - 1, nodes, 16)
    indices = np.indices(data.shape[:-1]).transpose(1, 2, 3, 0)
    if not np.array_equal(data[..., :3], indices + [0, 2, 0]):
        raise ValueError("Invalid Q1 support path ordering")

    # Left leg, right leg, waist roll/yaw, left arm, right arm, base angles,
    # pelvis height and two support indicators for the hands and elbows.
    path = np.zeros((2, frames, nodes, 27), dtype=np.float32)
    motion = path[:, 1:]
    motion[..., :6] = data[..., 3:9]
    motion[..., 6:12] = data[..., 3:9] * [1, -1, -1, 1, 1, -1]
    motion[..., 14:18] = data[..., 9:13]
    motion[..., 18:22] = data[..., 9:13] * [1, -1, -1, 1]
    motion[..., 24:] = data[..., 13:]
    for d, ref in enumerate(refs):
        angles = np.array(ref["torso"])
        motion[d, :, :, 22:24] = np.linspace(angles[:-1], angles[1:], nodes, axis=1)
        endpoints = np.c_[ref["poses"], angles, ref["min_height"]]
        if not (np.allclose(motion[d, :, 0, :25], endpoints[:-1], atol=1e-6)
                and np.allclose(motion[d, :, -1, :25], endpoints[1:], atol=1e-6)):
            raise ValueError("Q1 reference and support path disagree. Regenerate with resources/Q1/retarget.py")
    path[:, 0] = motion[:, 0, :1]
    return path
