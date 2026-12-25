"""Differentiable G1+ kinematics in Isaac Gym's xyzw quaternion convention."""

import math

import torch


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def angle_xy(vec):
    # Avoid atan2(0, 0) and its undefined gradient for stationary balls.
    x, y = vec[..., :2].unbind(-1)
    return torch.atan2(y, torch.where(x.square() + y.square() < 1e-10, torch.ones_like(x), x))


def multiply(a, b):
    v, w = a[..., :3], a[..., 3:]
    u, s = b[..., :3], b[..., 3:]
    return torch.cat((w * u + s * v + torch.cross(v, u, dim=-1),
                      w * s - (v * u).sum(-1, keepdim=True)), -1)


def rotate(q, vector):
    axis = q[..., :3]
    uv = torch.cross(axis, vector, dim=-1)
    return vector + 2 * (q[..., 3:] * uv + torch.cross(axis, uv, dim=-1))


def inverse_rotate(q, vector):
    return rotate(torch.cat((-q[..., :3], q[..., 3:]), -1), vector)


def yaw(q):
    x, y, z, w = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def local_xy(vector, heading):
    x, y = vector[..., :2].unbind(-1)
    c, s = heading.cos(), heading.sin()
    return torch.stack((x * c + y * s, y * c - x * s), -1)


def _axis_quat(angle, axis):
    half = angle * 0.5
    parts = [torch.zeros_like(half)] * 3 + [half.cos()]
    parts[axis] = half.sin()
    return torch.stack(parts, -1)


def ankles(pos, quat, joints):
    """Left/right ankle roll links from resources/G1/G1Plus_locomotion.urdf.

    Both leg chains are children of the pelvis, independent of waist yaw.
    Hip roll and knee joint frames have opposite fixed pitch rotations.
    """
    hip, roll, twist, knee, pitch, ankle = joints[..., 1:].unflatten(-1, (2, 6)).unbind(-1)
    one = torch.ones_like(hip)
    side = torch.stack((one[..., 0], -one[..., 1]), -1)

    def offset(x, y, z):
        return torch.stack((one * x, side * y, one * z), -1)

    p = pos.unsqueeze(-2) + rotate(quat.unsqueeze(-2), offset(0., 0.064452, -0.1027))
    q = multiply(quat.unsqueeze(-2), _axis_quat(hip, 1))
    p = p + rotate(q, offset(0., 0.052, -0.030465))
    q = multiply(multiply(q, _axis_quat(one * -0.1749, 1)), _axis_quat(roll, 0))
    p = p + rotate(q, offset(0.025001, 0., -0.12412))
    q = multiply(q, _axis_quat(twist, 2))
    p = p + rotate(q, offset(-0.078273, 0.0021489, -0.17734))
    q = multiply(q, _axis_quat(knee + 0.1749, 1))
    p = p + rotate(q, offset(0., -0.000094445, -0.30001))
    q = multiply(q, _axis_quat(pitch, 1))
    p = p + rotate(q, offset(0., 0., -0.017558))
    return p, multiply(q, _axis_quat(ankle, 0))
