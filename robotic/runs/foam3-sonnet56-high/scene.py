"""Calibrated scene: camera, arm bases, table height, foam piece geometry, silhouettes."""
import json, os
import numpy as np
from scipy.spatial.transform import Rotation as R
from geom import Camera, hull, box, link_poses, raster
from robot import arm_shapes, finger_side

HERE = os.path.dirname(os.path.abspath(__file__))
W_IMG, H_IMG = 640, 480

def load_params(path=None):
    with open(path or os.path.join(HERE, 'params.json')) as f:
        return json.load(f)

class Scene:
    def __init__(self, P):
        self.P = P
        C = P['calib']
        self.cam = Camera(C['f'], C['cam_pos'], C['cam_rotvec'], C.get('cx', 320.0), C.get('cy', 240.0), C.get('k1', 0.0))
        self.base = {'left': (np.eye(3), np.array(C.get('left_pos', (0.0, 0.0, 0.0)), float)),
                     'right': (R.from_euler('z', C['right_yaw']).as_matrix(), np.array(C['right_pos']))}
        self.zt = C['table_z']
        self.shapes = [(f, n, hull(v)) for f, n, v in arm_shapes(P.get('robot', {}))]
        self.parts = foam_parts(P['box'])
        V, F, ids, off = [], [], [], 0
        for i, (lo, hi, n) in enumerate(self.parts):
            v, f = hull(box((lo+hi)/2, hi-lo))
            V.append(v); F.append(f+off); off += len(v); ids.append(np.full(len(f), i))
        self.box_V, self.box_F, self.box_part = np.vstack(V), np.vstack(F), np.concatenate(ids)

    def robot_world(self, joints_l, joints_r):
        """world vertices of every arm shape: list of (V, F, frame, name, arm).
        joints: 6 angles, optionally followed by the finger travel (m)"""
        out = []
        for arm, q in (('left', joints_l), ('right', joints_r)):
            Rb, pb = self.base[arm]
            lp = link_poses(q)
            for f, n, (V, F) in self.shapes:
                Rm, pm = lp[f]
                if len(q) > 6 and finger_side(n):
                    V = V + (0.0, finger_side(n)*q[6], 0.0)
                out.append(((V @ Rm.T + pm) @ Rb.T + pb, F, f, n, arm))
        return out

    def robot_depth(self, joints_l, joints_r, scale=1.0):
        """inverse-depth buffer of the robot alone, at image size * scale"""
        T, Z = [], []
        for V, F, *_ in self.robot_world(joints_l, joints_r):
            uv, z = self.cam.project(V)
            T.append(uv[F]); Z.append(z[F])
        T, Z = np.vstack(T)*scale, np.vstack(Z)
        zb, _ = raster(T, Z, np.zeros(len(Z), np.int32), int(W_IMG*scale), int(H_IMG*scale))
        return zb

    def box_mask(self, pos, mat, robot_zb=None, scale=1.0):
        """visible pixels of the foam piece with centre pos and rotation matrix mat"""
        uv, z = self.cam.project(self.box_V @ mat.T + pos)
        w, h = int(W_IMG*scale), int(H_IMG*scale)
        zb = np.zeros((h, w), np.float32) if robot_zb is None else robot_zb.copy()
        _, out = raster(uv[self.box_F]*scale, z[self.box_F], np.ones(len(self.box_F), np.int32), w, h, zb)
        return out == 1

def foam_parts(B):
    """The foam piece as a union of boxes [(lo, hi, name)], origin at the centre of its bounding box.
    Flat pose: x across (left to right), y from near to far, z up. It is a slotted plate with a raised
    centre panel, a notched wall on each side and short lips at the near corners."""
    W, L, H = B['W'], B['L'], B['H']
    hb, tw, hp = B['hb'], B['tw'], B['hp']
    x, y, z = W/2, L/2, H/2
    g0, g1 = B['g0'], B['g1']
    parts = []
    def add(x0, x1, y0, y1, z0, z1, name):
        parts.append((np.array([x0, y0, z0-z]), np.array([x1, y1, z1-z]), name))
    add(-x, x, -y, y, 0, hb, 'plate')
    pw, px = B['pw'], B['px']
    add(px-pw, px+pw, -y+B['pn'], y-B['pf'], hb, hp, 'panel')
    # side walls, each with a notch cut from the top
    for side, x0, x1, depth in (('l', -x, -x+tw, B['notch_l']), ('r', x-tw, x, B['notch_r'])):
        add(x0, x1, -y, g0, hb, H, 'wall_%s_near' % side)
        add(x0, x1, g1, y, hb, H, 'wall_%s_far' % side)
        if depth < H - hb - 1e-4:
            add(x0, x1, g0, g1, hb, H-depth, 'wall_%s_mid' % side)
    ll = B['lip']
    add(-x+tw, B['lip_lx'], -y, -y+ll, hb, H, 'lip_l')
    add(B['lip_rx'], x-tw, -y, -y+ll, hb, H, 'lip_r')
    return parts
