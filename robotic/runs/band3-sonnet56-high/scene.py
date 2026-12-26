"""Calibrated scene: camera, arm (public SO-101 model with fitted servo gains, offsets and gravity sag), gripper shape, board, wall and pins.
All constants were fitted to the three development videos (see NOTES.md)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

W, H_IMG = 640, 480
CAM_RVEC = np.array([2.076176, 2.389488, -0.171798])
CAM_TVEC = np.array([0.051949, -0.261094, 0.439962])
F, CX, CY, K1, K2 = 753.6006, 270.4631, 260.3556, -0.551353, -0.001512
RC = Rot.from_rotvec(CAM_RVEC).as_matrix()
CAM_POS = -RC.T @ CAM_TVEC

DELAY = -0.026                      # video frame i shows the robot at time t[i] + DELAY
GAIN = np.array([0.989, 1.007, 1.005, 1.023, 1.0])         # servo scale
OFFSET = np.array([-0.84, -3.50, -4.57, 2.44, -90.0])      # deg, added to the scaled recorded joints
SAG = np.array([3.45, -2.03])       # deg per 0.2 m of gravity moment arm, shoulder_lift and elbow

TABLE_Z = -0.063
BOARD_ORG = np.array([0.23447, 0.01834, TABLE_Z])
PSI = 0.11594                       # yaw of board and wall relative to the arm base
AX_U = np.array([-np.sin(PSI), np.cos(PSI), 0.0])           # along the wall
AX_V = np.array([np.cos(PSI), np.sin(PSI), 0.0])            # from the base towards the wall
WALL_V = 0.12697                    # wall plane: (p - BOARD_ORG).AX_V = WALL_V
PIN_LEN, PIN_CAP_LEN, PIN_CAP_R, PIN_R = 0.05756, 0.00962, 0.01547, 0.00991
PINS_UZ = np.array([[-0.07550, 0.07759], [-0.02990, 0.16401], [0.05672, 0.13637]])  # (along wall, height above board)
SCREW_U, SCREW_S, SCREW_DV = 0.07348, 0.01460, 0.15589


def pin_segments(p=None):
    """(base on the wall, free end) of each pin. p: fitted corrections pin_du, pin_dz, pin_dx (length) and
    pin_s0..2, which slide one pin along the camera's line of sight: that changes its height (which one camera
    looking down on it can hardly measure) without moving it in the picture."""
    du, dz, dx = (p['pin_du'], p['pin_dz'], p['pin_dx']) if p else (0.0, 0.0, 0.0)
    out = []
    for k, (u, z) in enumerate(PINS_UZ):
        base = BOARD_ORG + WALL_V * AX_V + (u + du) * AX_U + np.array([0, 0, z + dz])
        end = base - (PIN_LEN + dx) * AX_V
        s = 1.0 + (p['pin_s%d' % k] if p else 0.0)
        out.append((CAM_POS + (base - CAM_POS) * s, CAM_POS + (end - CAM_POS) * s))
    return out


def seen_pins(p):
    """Parameters that draw the pins at their fitted distance from the camera but exactly where the pictures show them
    (for the masks and the camera view): the fitted height correction becomes a shift along the camera ray."""
    q = dict(p, pin_du=0.0, pin_dz=0.0, pin_dx=0.0)
    for k, (u, z) in enumerate(PINS_UZ):
        q['pin_s%d' % k] = p['pin_s%d' % k] - p['pin_dz'] / (CAM_POS[2] - TABLE_Z - z)
    return q


def project(P):
    """World points (n,3) -> pixels (n,2) and depth (n)."""
    X = P @ RC.T + CAM_TVEC
    z = X[:, 2]
    x, y = X[:, 0] / z, X[:, 1] / z
    r2 = x * x + y * y
    # the distortion polynomial is only monotonic near the image; clamp far outside it
    r2c = np.minimum(r2, 0.55)
    d = 1 + K1 * r2c + K2 * r2c * r2c
    return np.stack([F * x * d + CX, F * y * d + CY], 1), z


def ray_dirs(uv):
    """Pixels (n,2) -> world ray directions from CAM_POS."""
    xd = (uv[:, 0] - CX) / F
    yd = (uv[:, 1] - CY) / F
    x, y = xd.copy(), yd.copy()
    for _ in range(40):
        r2 = np.minimum(x * x + y * y, 0.55)
        s = 1 + K1 * r2 + K2 * r2 * r2
        x, y = 0.5 * x + 0.5 * xd / s, 0.5 * y + 0.5 * yd / s
    return np.stack([x, y, np.ones_like(x)], 1) @ RC


def backproject_z(uv, z):
    d = ray_dirs(uv)
    t = (z - CAM_POS[2]) / d[:, 2]
    return CAM_POS + t[:, None] * d


# ---------------------------------------------------------------- arm
def _T(xyz, rpy):
    M = np.eye(4)
    M[:3, :3] = Rot.from_euler('xyz', rpy).as_matrix()
    M[:3, 3] = xyz
    return M


CHAIN = [_T([0.0388353, 0, 0.0624], [np.pi, 0, -np.pi]),
         _T([-0.0303992, -0.0182778, -0.0542], [-np.pi / 2, -np.pi / 2, 0]),
         _T([-0.11257, -0.028, 0], [0, 0, np.pi / 2]),
         _T([-0.1349, 0.0052, 0], [0, 0, -np.pi / 2]),
         _T([0, -0.0611, 0.0181], [np.pi / 2, 0.0486795, np.pi])]


def fk(q_deg):
    """Frames of shoulder, upper arm, forearm, wrist, gripper for one joint vector (already corrected)."""
    M = np.eye(4)
    out = []
    for Ti, a in zip(CHAIN, np.radians(q_deg)):
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        M = M @ Ti @ R
        out.append(M)
    return out


def correct(q):
    """Recorded joints -> joints of the real arm (servo offsets and sag under gravity)."""
    q = GAIN * np.asarray(q, float) + OFFSET
    Ms = fk(q)
    tip = Ms[4][:3, 3]
    for k, j in enumerate((1, 2)):
        tau = np.dot(np.cross(tip - Ms[j][:3, 3], [0, 0, -1.0]), Ms[j][:3, 2])
        q[j] += SAG[k] * tau / 0.2
    return q


# ---------------------------------------------------------------- gripper
GRIP0 = 1.309                     # recorded value of the closed gripper
JAW_GAIN = 0.0192                 # rad per recorded gripper unit
JAW_PIVOT = np.array([0.0202, 0.0, -0.0234])


def jaw_points(P, g):
    """Rotate points of the moving jaw (given in the closed pose, gripper frame) to opening g."""
    th = JAW_GAIN * (g - GRIP0)
    v = P - JAW_PIVOT
    c, s = np.cos(th), np.sin(th)
    return JAW_PIVOT + np.stack([v[..., 0] * c - v[..., 2] * s, v[..., 1], v[..., 0] * s + v[..., 2] * c], -1)
