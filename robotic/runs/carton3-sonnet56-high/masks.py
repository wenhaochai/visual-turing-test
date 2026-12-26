"""Visible box silhouette as the recorded camera sees it, and the start pose from the first frame."""
import numpy as np
import cv2
from scipy.optimize import minimize

from model import (CAM_R, CAM_t, CAM_f, CAM_c, CAM_POS, W, H, project, hand_geoms, wrist_geoms,
                   hand_poses, arm_fk, CAL, start_pose)

_CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def _sphere_pts(r, n=14):
    u = np.linspace(0, 2 * np.pi, n, endpoint=False)
    out = [np.c_[np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.full(n, np.sin(v))]
           for v in (-1.0, -0.45, 0, 0.45, 1.0)]
    out.append(np.array([[0, 0, 1.0], [0, 0, -1.0]]))
    return np.vstack(out) * r


def shape_points(g):
    """Vertices whose convex hull is the shape (in the frame of its body)."""
    if g['type'] == 'box':
        return g['c'] + _CUBE * g['h']
    s = _sphere_pts(g['r'])
    return np.vstack([g['a'] + s, g['b'] + s])


_links, _palm = hand_geoms()
_HAND_PTS = {key: [shape_points(g) for g in gs] for key, gs in _links.items()}
_HAND_PTS['palm'] = [shape_points(g) for g in _palm]
_HAND_PTS['wrist'] = [shape_points(g) for g in wrist_geoms()]
_ARM = [(la, np.array(a), lb, np.array(b), r) for la, a, lb, b, r in CAL['arm_caps']]
_S = {}


def occluder_hulls(joints, fingers, flange_p, flange_R, q=None, off=(0, 0, 0)):
    """Convex pieces of the robot in world coordinates for one robot row."""
    out = []
    poses = hand_poses(fingers, flange_p, flange_R, off, q)
    for key, plist in _HAND_PTS.items():
        R, p = poses[key]
        for pts in plist:
            out.append(pts @ R.T + p)
    T = arm_fk(joints)
    for k, (la, a, lb, b, r) in enumerate(_ARM):
        A = T[la][:3, :3] @ a + T[la][:3, 3]
        B = T[lb][:3, :3] @ b + T[lb][:3, 3]
        if k not in _S:
            _S[k] = _sphere_pts(r)
        n = max(1, int(np.linalg.norm(B - A) / 0.06) + 1)
        for i in range(n):
            out.append(np.vstack([A + (B - A) * (i / n) + _S[k], A + (B - A) * ((i + 1) / n) + _S[k]]))
    return out


def box_vertices(center, R, size):
    return (_CUBE * size / 2) @ R.T + center


def box_silhouette(center, R, size):
    """(mask, depth) of the whole box; depth is inf outside the box."""
    uv, z = project(box_vertices(center, R, size))
    mask = np.zeros((H, W), np.uint8)
    if z.min() < 0.05 or not np.isfinite(uv).all():
        return mask.astype(bool), None, None
    hull = cv2.convexHull((np.clip(uv, -5000, 5000) * 16).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1, 8, 4)
    x0, y0, w, h = cv2.boundingRect(mask)
    if w == 0 or h == 0:
        return mask.astype(bool), None, None
    # depth of the front surface by ray / box intersection (slab method)
    ys, xs = np.nonzero(mask[y0:y0 + h, x0:x0 + w])
    xs = xs + x0
    ys = ys + y0
    d_cam = np.c_[(xs - CAM_c[0]) / CAM_f, (ys - CAM_c[1]) / CAM_f, np.ones(len(xs))]
    d_obj = d_cam @ CAM_R @ R
    o_obj = (CAM_POS - center) @ R
    d_obj = np.where(np.abs(d_obj) < 1e-9, 1e-9, d_obj)
    t1 = (-size / 2 - o_obj) / d_obj
    t2 = (size / 2 - o_obj) / d_obj
    tn = np.minimum(t1, t2).max(1)
    return mask.astype(bool), (ys, xs), tn


def visible_box(center, R, size, hulls):
    mask, pix, depth = box_silhouette(center, R, size)
    if pix is None:
        return mask
    ys, xs = pix
    bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
    zmap = np.full((by1 - by0 + 1, bx1 - bx0 + 1), -np.inf, np.float32)
    zmap[ys - by0, xs - bx0] = depth
    vis = mask.copy()
    sub = vis[by0:by1 + 1, bx0:bx1 + 1]
    far = depth.max()
    occ = np.zeros(zmap.shape, np.uint8)
    for P in hulls:
        uv, z = project(P)
        zc = 0.5 * (z.min() + z.max())
        if z.min() < 0.05 or z.min() > far:
            continue
        if uv[:, 0].max() < bx0 or uv[:, 0].min() > bx1 or uv[:, 1].max() < by0 or uv[:, 1].min() > by1:
            continue
        hull = cv2.convexHull(((uv - [bx0, by0]) * 16).astype(np.int32))
        occ[:] = 0
        cv2.fillConvexPoly(occ, hull, 1, 8, 4)
        sub[(occ > 0) & (zmap > zc)] = False
    return vis


def robot_hulls_all(rob):
    return [occluder_hulls(rob['joints'][k], rob['fingers'][k], rob['hand'][k], rob['hand_rot'][k])
            for k in range(len(rob['t']))]


def frame_hulls(rob, rows, hand_hist, P):
    """Occluders of every video frame: the arm from the recorded joints, the hand with the
    finger angles that the simulation computed."""
    off = [P['off_x'], P['off_y'], P['off_z']]
    w = np.array([P['wx'], P['wy'], P['wz']])
    return [occluder_hulls(rob['joints'][r], rob['fingers'][r], rob['hand'][r] + w, rob['hand_rot'][r],
                           hand_hist[k], off) for k, r in enumerate(rows)]


def frame_rows(rob, lag):
    """Robot row (fractional -> nearest) that shows in each video frame."""
    t = rob['t'] - rob['t'][0]
    idx = np.searchsorted(t, np.clip(t - lag * 0.1, 0, None) + 0.05) - 1
    return np.clip(idx, 0, len(t) - 1)


def fit_start(mask, up_penalty=0.03):
    """(x, y, yaw, up) of a box resting on the table whose silhouette matches the first-frame mask."""
    mask = mask > 0
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.array([0.53, 0.0, 0.7, 2.0])
    # first guess of the position: back-project the mask centroid to the plane at mid-height
    d = np.array([(xs.mean() - CAM_c[0]) / CAM_f, (ys.mean() - CAM_c[1]) / CAM_f, 1.0]) @ CAM_R
    mask8 = mask.astype(np.uint8)

    def iou(x, up):
        c, R, size = start_pose((x[0], x[1], x[2], up))
        uv, z = project(box_vertices(c, R, size))
        if z.min() < 0.05:
            return 0.0
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull((np.clip(uv, -5000, 5000) * 16).astype(np.int32)), 1, 8, 4)
        inter = cv2.countNonZero(m & mask8)
        union = cv2.countNonZero(m | mask8)
        return inter / max(union, 1)

    best = None
    for up in (2, 0, 1):
        _, _, size = start_pose((0, 0, 0, up))
        c0, _, _ = start_pose((0, 0, 0, up))
        s = (c0[2] - CAM_POS[2]) / d[2]
        p0 = CAM_POS + s * d
        cands = []
        for yaw in np.linspace(-np.pi / 2, np.pi / 2, 24, endpoint=False):
            cands.append((iou((p0[0], p0[1], yaw), up), p0[0], p0[1], yaw))
        cands.sort(reverse=True)
        for _, x, y, yaw in cands[:3]:
            x0 = np.array([x, y, yaw])
            res = minimize(lambda v: -iou(v, up), x0, method='Nelder-Mead',
                           options={'initial_simplex': np.vstack([x0, x0 + np.diag([0.03, 0.03, 0.15])]),
                                    'maxiter': 300, 'xatol': 1e-4, 'fatol': 1e-6})
            score = -res.fun - (up_penalty if up != 2 else 0.0)
            if best is None or score > best[0]:
                best = (score, np.r_[res.x, up])
        if up == 2 and best[0] > 0.93:
            break
    return best[1]
