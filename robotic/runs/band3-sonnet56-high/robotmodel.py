"""Visual model of the arm: convex solids per body, fitted to the silhouettes in the development videos.
Used to hide what the arm covers in the masks and to draw the videos (contact uses physics.py's solids)."""
import numpy as np
from scipy.spatial import ConvexHull
import physics

# (body, x0, x1, y0, y1, z0, z1, colour)   bodies: 0 gripper, 1 moving jaw, 2 wrist, 3 forearm, 4 upper arm, 5 shoulder
PURPLE, BLACK, LIGHT, WHITE = (232, 66, 104), (45, 38, 38), (238, 80, 118), (225, 225, 225)   # BGR
BOXES = [
    (0, -0.0394, 0.0258, -0.0182, 0.0163, -0.0513, 0.0459, PURPLE),
    (0, -0.0281, 0.0090, -0.0260, 0.0300, 0.0066, 0.0443, PURPLE),
    (0, -0.0322, 0.0170, -0.0077, 0.0588, -0.0333, -0.0243, PURPLE),
    (0, -0.0310, 0.0120, 0.0669, 0.0800, -0.0619, -0.0348, LIGHT),
    (0, -0.0329, 0.0149, 0.0502, 0.0701, -0.0493, -0.0310, BLACK),
    (2, -0.0117, 0.0352, -0.1107, -0.0159, -0.0106, 0.0325, PURPLE),
    (2, -0.0027, 0.0308, -0.0472, 0.0227, -0.0098, 0.0425, PURPLE),
    (3, -0.1313, -0.0146, -0.0110, 0.0075, -0.0099, 0.0504, PURPLE),
    (3, -0.1472, 0.0274, -0.0125, 0.0200, 0.0053, 0.0481, PURPLE),
    (3, 0.0107, 0.0247, -0.0064, 0.0150, -0.0061, 0.0543, BLACK),
    (4, -0.1097, -0.0838, -0.0509, 0.0120, -0.0100, 0.0400, PURPLE),
    (4, -0.0850, -0.0120, -0.0180, 0.0140, 0.0000, 0.0360, PURPLE),
    (4, -0.0200, 0.0180, -0.0220, 0.0220, -0.0040, 0.0400, BLACK),
    (5, -0.0350, 0.0350, -0.0600, 0.0200, -0.0300, 0.0300, PURPLE),
    (2, -0.0040, 0.0045, -0.0988, -0.0076, 0.0380, 0.0564, PURPLE),
    (3, -0.1539, 0.0685, 0.0240, 0.0305, 0.0090, 0.0215, PURPLE),
    (0, -0.0060, 0.0023, 0.0300, 0.0381, 0.0127, 0.0443, PURPLE),
]
def _slab(corners, z0, z1):
    """Vertices of a flat four-cornered part of the gripper: corners (x, y), from height z0 to z1."""
    return np.array([[x, y, z] for x, y in corners for z in (z0, z1)])


# the face of the gripper motor, triangulated from two views
MOTOR = np.array([[0.0383, -0.0079, -0.0035], [0.0285, 0.0184, -0.0051], [0.0382, 0.0225, -0.0233],
                  [0.0419, -0.0056, -0.0234]])

# drawn only: that motor, the face of the wrist camera's mount with its two tabs, the white plug and the cable leaving it
# (outlines measured on a first frame)
DETAILS = [
    (0, np.vstack([MOTOR, MOTOR - [0.016, 0.0, 0.0]]), BLACK),
    (0, _slab([(0.0145, 0.0490), (-0.0263, 0.0405), (-0.0314, 0.1018), (0.0050, 0.1075)], -0.0345, -0.0302), PURPLE),
    (0, _slab([(0.0048, 0.0752), (-0.0004, 0.0742), (-0.0025, 0.0866), (0.0027, 0.0877)], -0.0303, -0.0292), LIGHT),
    (0, _slab([(-0.0167, 0.0711), (-0.0224, 0.0699), (-0.0239, 0.0825), (-0.0183, 0.0837)], -0.0303, -0.0292), LIGHT),
    (0, _slab([(-0.0036, 0.0651), (-0.0134, 0.0631), (-0.0144, 0.0712), (-0.0048, 0.0731)], -0.0245, -0.0232), WHITE),
    (0, _slab([(0.0012, 0.0190), (-0.0013, 0.0185), (-0.0094, 0.0643), (-0.0072, 0.0648)], -0.0243, -0.0225), BLACK),
]


def solids(boxes=BOXES, p=None, details=()):
    """[(body, vertices, faces, colour)] with outward-facing triangles. With the physics parameters p the fingers are
    exactly the solids the band touches (used for the videos); without, the outline fitted to the pictures."""
    out = []
    items = [(b[0], physics.box(*b[1:7]), b[7]) for b in boxes]
    if p is None:
        fixed, moving, shift = physics.jaw_pieces(physics.FIXED_JAW), physics.jaw_pieces(physics.MOVING_JAW), 0.0
    else:
        fixed = physics.jaw_pieces(physics.FIXED_JAW, p['jaw_off'])
        moving = physics.jaw_pieces(physics.moving_jaw(p['jaw_gap']), -p['jaw_off'])
        shift = np.array([p['grip_dx'], p['grip_dy'], p['grip_dz']])
    items += [(0, V + shift, PURPLE) for V in fixed]
    items += [(1, V + shift, PURPLE) for V in moving]
    items += list(details)
    for body, V, col in items:
        h = ConvexHull(V)
        F = h.simplices.copy()
        for i, (f, eq) in enumerate(zip(F, h.equations)):
            a, b, c = V[f]
            if np.dot(np.cross(b - a, c - a), eq[:3]) < 0:
                F[i] = f[[0, 2, 1]]
        out.append((body, V, F, col))
    return out


def world_triangles(S, pose):
    """pose: (6,12) from physics.body_poses -> (triangles (n,3,3), colours (n,3))."""
    T, C = [], []
    for body, V, F, col in S:
        R = pose[body, :9].reshape(3, 3)
        W = V @ R.T + pose[body, 9:]
        T.append(W[F])
        C.append(np.repeat([col], len(F), 0))
    return np.concatenate(T), np.concatenate(C)
