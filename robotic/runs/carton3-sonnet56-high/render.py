"""Small software renderer (no GPU needed) for camera.mp4 and novel.mp4."""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot

from model import (CAL, CAM_R, CAM_t, CAM_f, CAM_c, CAM_POS, W, H, TABLE_Z, MOUNT_R, MOUNT_t,
                   hand_geoms, arm_fk, hand_q, CHAINS)

SS = 2  # supersampling
LIGHT = np.array([0.35, -0.15, 0.92])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


# ------------------------------------------------------------------ meshes (vertices, triangles, normals)
def _capsule_mesh(a, b, r, n=14, m=4):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    d = d / L if L > 1e-9 else np.array([0, 0, 1.0])
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
    V, N = [], []
    levels = [(a, -np.pi / 2 + i * np.pi / 2 / m) for i in range(m + 1)] + \
             [(b, i * np.pi / 2 / m) for i in range(m + 1)]
    for c, phi in levels:
        nn = np.cos(phi) * ring + np.sin(phi) * d
        V.append(c + r * nn)
        N.append(nn)
    V, N = np.vstack(V), np.vstack(N)
    F = []
    for i in range(len(levels) - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            F += [(p, q, p + n), (q, q + n, p + n)]
    return V, np.array(F), N


def _cylinder_mesh(a, b, r, n=20):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
    V = [a + r * ring, b + r * ring, a + r * ring, [a], b + r * ring, [b]]
    N = [ring, ring, np.tile(-d, (n, 1)), [-d], np.tile(d, (n, 1)), [d]]
    V, N = np.vstack(V), np.vstack(N)
    F = []
    for j in range(n):
        k = (j + 1) % n
        F += [(j, k, j + n), (k, k + n, j + n), (2 * n + j, 3 * n, 2 * n + k),
              (3 * n + 1 + j, 3 * n + 1 + k, 4 * n + 1)]
    return V, np.array(F), N


def _frame_perp(d):
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def _sweep(points, radii, n=20, caps=True):
    """Tube with varying radius along a polyline."""
    P = np.asarray(points, float)
    R = np.broadcast_to(np.asarray(radii, float), (len(P),))
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    u, _ = _frame_perp(T[0])
    V, N = [], []
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for p, t, r in zip(P, T, R):
        u = u - (u @ t) * t
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
        V.append(p + r * ring)
        N.append(ring)
    F = []
    for i in range(len(P) - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            F += [(a, b, a + n), (b, b + n, a + n)]
    if caps:
        for end, sign in ((0, -1.0), (len(P) - 1, 1.0)):
            base = sum(len(x) for x in V)
            V.append(np.vstack([V[end], P[end]]))
            N.append(np.tile(sign * T[end], (n + 1, 1)))
            F += [(base + j, base + (j + 1) % n, base + n) for j in range(n)]
    return np.vstack(V), np.array(F), np.vstack(N)


def _rounded_cylinder(a, b, r, c=0.014, n=22):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    z = [0, 0.3 * c, c, L - c, L - 0.3 * c, L]
    rr = [r - 0.7 * c, r - 0.2 * c, r, r, r - 0.2 * c, r - 0.7 * c]
    V, F, N = _sweep([a + d * s for s in z], rr, n)
    return V, F, N


def _bezier(p, n=12):
    p = [np.asarray(x, float) for x in p]
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t)**3 * p[0] + 3 * (1 - t)**2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3])


def arm_parts():
    """xArm7-like shell in the link frames of the public kinematic model."""
    parts = []

    def add(link, mesh, color=WHITE, shiny=0.25, shadow=True):
        parts.append(Part(('link', link), mesh, color, shiny, shadow))

    def tube(link, pts, radii):
        add(link, _sweep(pts, radii, caps=False))

    # sizes are fitted to the outline of the real arm in the videos (calib.json)
    shell = CAL['arm_shell']

    def cyl(name, link, c=0.014, color=WHITE, shiny=0.25):
        a, b, r = shell['cyl'][name]
        add(link, _rounded_cylinder(a, b, r, min(c, 0.4 * r)), color, shiny)

    cyl('base', 0, 0.006, SILVER, 0.5)
    add(0, _rounded_cylinder((0, 0, -0.004), (0, 0, 0.018), 0.064, 0.004), SILVER, 0.5)
    cyl('j1', 1)
    cyl('sh', 2, 0.022)
    cyl('up', 2, 0.012)
    add(2, _rounded_cylinder((0, -0.114, 0), (0, -0.152, 0), 0.0535, 0.003), SILVER, 0.6)
    add(2, _rounded_cylinder((0, -0.145, 0), (0, -0.195, 0), 0.050, 0.003))
    cyl('l3', 3)
    cyl('el', 4, 0.022)
    cyl('el2', 4, 0.018)
    for name, link, n in (('fa1', 4, 16), ('fa2', 4, 10), ('w67', 6, 10)):
        pts, rr = shell['tube'][name]
        tube(link, _bezier(pts, n), np.linspace(rr[0], rr[1], n))
    cyl('w5', 5, 0.018)
    add(5, _rounded_cylinder((0, 0, -0.062), (0, 0, -0.040), 0.049, 0.003), SILVER, 0.6)
    cyl('w6', 6, 0.020)
    cyl('w7', 7, 0.005)
    return parts


_FACES = [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]  # (axis, side)


def _face_quad(axis, side, h):
    i, j = [k for k in range(3) if k != axis]
    q = []
    for si, sj in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = np.zeros(3)
        p[axis] = side * h[axis]
        p[i] = si * h[i]
        p[j] = sj * h[j]
        q.append(p)
    return np.array(q)


def _box_mesh(c, h):
    V, F, N = [], [], []
    for axis, side in _FACES:
        n = np.zeros(3)
        n[axis] = side
        base = len(V) * 4
        V.append(np.asarray(c) + _face_quad(axis, side, h))
        N.append(np.tile(n, (4, 1)))
        F += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return np.vstack(V), np.array(F), np.vstack(N)


class Part:
    """A mesh attached to a body; colour is BGR."""

    def __init__(self, body, mesh, color, shiny=0.0, shadow=True):
        self.body = body
        self.V, self.F, self.N = mesh
        self.color = np.array(color, np.float32)
        self.shiny = shiny
        self.shadow = shadow


WHITE, SILVER, BLACK, DARK, TIP = (232, 234, 236), (170, 168, 164), (30, 28, 28), (52, 48, 46), (215, 236, 240)


def robot_parts():
    parts = arm_parts()
    # wrist and flange
    parts.append(Part(('flange',), _cylinder_mesh((0, 0, -0.064), (0, 0, -0.006), 0.045), SILVER, 0.6))
    parts.append(Part(('flange',), _cylinder_mesh((0, 0, -0.006), (0, 0, 0.004), 0.047), (120, 118, 116), 0.4))
    # mounting plate between flange and palm (given in the flange frame)
    parts.append(Part(('flange',), _box_mesh((0.035, 0.0, 0.012), np.array((0.055, 0.040, 0.007))), BLACK, 0.2))
    # hand
    links, palm = hand_geoms()
    for g in palm:
        parts.append(Part(('hand', 'palm'), _box_mesh(g['c'], g['h']), BLACK, 0.15))
    for (i, k), gs in links.items():
        for gi, g in enumerate(gs):
            if g['type'] == 'box':
                parts.append(Part(('hand', (i, k)), _box_mesh(g['c'], g['h'] * 0.97), BLACK if k % 2 else DARK, 0.15))
                for s in (-1, 1):  # servo horn
                    c = g['c'] + [0, s * g['h'][1], 0]
                    parts.append(Part(('hand', (i, k)), _cylinder_mesh(c, c + [0, s * 0.002, 0], 0.006, 8),
                                      (95, 95, 100), 0.3, False))
            else:
                if k == 3 and gi == 1:
                    parts.append(Part(('hand', (i, k)), _capsule_mesh(g['a'], g['b'], g['r'], 12, 3), TIP, 0.1))
                else:
                    v = g['b'] - g['a']
                    mid = (g['a'] + g['b']) / 2
                    zz = v / np.linalg.norm(v)
                    xx = np.cross(zz, [0, 1.0, 0] if abs(zz[1]) < 0.9 else [1.0, 0, 0])
                    xx /= np.linalg.norm(xx)
                    yy = np.cross(zz, xx)
                    R = np.c_[xx, yy, zz]
                    V, F, N = _box_mesh((0, 0, 0), np.array((g['r'] * 0.95, g['r'] * 0.95, np.linalg.norm(v) / 2 + 0.004)))
                    parts.append(Part(('hand', (i, k)), (V @ R.T + mid, F, N @ R.T), BLACK if k % 2 else DARK, 0.15))
    return parts


def robot_meshes(parts, joints, flange_p, flange_R, hand_q_row, hand_off, world_off):
    """World-frame meshes of the robot. The hand is drawn where the simulation has it."""
    T = arm_fk(joints)
    Rp = flange_R @ MOUNT_R
    pp = flange_p + flange_R @ (MOUNT_t + hand_off) + world_off
    poses = {'palm': (Rp, pp)}
    q = np.asarray(hand_q_row).reshape(4, 4)
    for i, chain in enumerate(CHAINS):
        R, p = Rp, pp
        for k, (off, axis) in enumerate(chain):
            p = p + R @ np.asarray(off)
            R = R @ Rot.from_rotvec(np.asarray(axis, float) * q[i, k]).as_matrix()
            poses[i, k] = (R, p)
    out = []
    for part in parts:
        kind = part.body[0]
        if kind == 'link':
            M = T[part.body[1]]
            R, p = M[:3, :3], M[:3, 3]
        elif kind == 'flange':
            R, p = flange_R, flange_p
        else:
            R, p = poses[part.body[1]]
        V, F, N = part.V @ R.T + p, part.F, part.N @ R.T
        out.append((V, F, N, part.color, part.shiny, part.shadow))
    return out


# ------------------------------------------------------------------ rasteriser
class View:
    def __init__(self, R, t, f, c, w=W, h=H, ss=SS):
        self.R, self.t = R, t
        self.f, self.c = f * ss, np.asarray(c, float) * ss + (ss - 1) / 2
        self.w, self.h, self.ss = w * ss, h * ss, ss
        self.pos = -R.T @ t

    def project(self, X):
        Xc = X @ self.R.T + self.t
        z = np.maximum(Xc[:, 2], 1e-3)
        return self.f * Xc[:, :2] / z[:, None] + self.c, Xc[:, 2]


def _raster(view, zbuf, img, uv, iz, F, cols, tex=None, uvw=None):
    """uv: screen points, iz: 1/depth, F: triangles, cols: per-vertex colours (n, 3)."""
    w, h = view.w, view.h
    P = uv[F]  # (m, 3, 2)
    mn = P.min(1)
    mx = P.max(1)
    x0 = np.clip(np.ceil(mn[:, 0]), 0, w).astype(int)
    x1 = np.clip(np.floor(mx[:, 0]) + 1, 0, w).astype(int)
    y0 = np.clip(np.ceil(mn[:, 1]), 0, h).astype(int)
    y1 = np.clip(np.floor(mx[:, 1]) + 1, 0, h).astype(int)
    area = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - \
           (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    ok = (x1 > x0) & (y1 > y0) & (np.abs(area) > 1e-9) & (iz[F] > 0).all(1)
    for k in np.nonzero(ok)[0]:
        (ax, ay), (bx, by), (cx, cy) = P[k]
        xs = np.arange(x0[k], x1[k])
        ys = np.arange(y0[k], y1[k])[:, None]
        inv = 1.0 / area[k]
        l1 = ((xs - ax) * (cy - ay) - (cx - ax) * (ys - ay)) * inv
        l2 = ((bx - ax) * (ys - ay) - (xs - ax) * (by - ay)) * inv
        l0 = 1 - l1 - l2
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not inside.any():
            continue
        i0, i1, i2 = F[k]
        z = l0 * iz[i0] + l1 * iz[i1] + l2 * iz[i2]  # 1/depth, larger is nearer
        sub = zbuf[y0[k]:y1[k], x0[k]:x1[k]]
        win = inside & (z > sub)
        if not win.any():
            continue
        sub[win] = z[win]
        a0, a1, a2 = l0[win], l1[win], l2[win]
        col = a0[:, None] * cols[i0] + a1[:, None] * cols[i1] + a2[:, None] * cols[i2]
        if tex is not None:
            zz = z[win]
            tu = (a0 * iz[i0] * uvw[i0, 0] + a1 * iz[i1] * uvw[i1, 0] + a2 * iz[i2] * uvw[i2, 0]) / zz
            tv = (a0 * iz[i0] * uvw[i0, 1] + a1 * iz[i1] * uvw[i1, 1] + a2 * iz[i2] * uvw[i2, 1]) / zz
            th, tw = tex.shape[:2]
            tu = np.clip(tu * (tw - 1) + 0.5, 0, tw - 1).astype(int)
            tv = np.clip(tv * (th - 1) + 0.5, 0, th - 1).astype(int)
            col = tex[tv, tu] * (col / 255.0)
        img[y0[k]:y1[k], x0[k]:x1[k]][win] = col


def shade(view, V, N, color, shiny):
    view_dir = view.pos - V
    view_dir /= np.linalg.norm(view_dir, axis=1)[:, None]
    nd = N @ LIGHT
    diff = 0.62 + 0.30 * np.clip(nd, 0, 1) + 0.12 * np.clip((N * view_dir).sum(1), 0, 1)
    hv = view_dir + LIGHT
    hv /= np.linalg.norm(hv, axis=1)[:, None]
    spec = shiny * np.clip((N * hv).sum(1), 0, 1) ** 24
    return np.clip(color[None] * diff[:, None] + 90 * spec[:, None], 0, 255).astype(np.float32)


def draw_meshes(view, zbuf, img, meshes):
    for V, F, N, color, shiny, _ in meshes:
        uv, z = view.project(V)
        if z.min() < 0.03:
            continue
        _raster(view, zbuf, img, uv, 1.0 / z, F, shade(view, V, N, color, shiny))


def shadow_mask(view, meshes, box_pts):
    """Soft shadow on the table, from a light high above."""
    m = np.zeros((view.h // view.ss, view.w // view.ss), np.float32)

    def cast(V, strength):
        s = (V[:, 2] - TABLE_Z) / LIGHT[2]
        Q = V - np.clip(s, 0, None)[:, None] * LIGHT
        Q[:, 2] = TABLE_Z
        uv, z = view.project(Q)
        if z.min() < 0.05:
            return
        uv = uv / view.ss
        if not np.isfinite(uv).all() or np.abs(uv).max() > 1e5:
            return
        cur = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(cur, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
        fade = strength / (1 + 6 * max(V[:, 2].mean() - TABLE_Z, 0))
        np.maximum(m, cur.astype(np.float32) * fade, out=m)

    cast(box_pts, 0.30)
    for V, F, N, color, shiny, sh in meshes:
        if sh and V[:, 2].min() < TABLE_Z + 0.3:
            cast(V, 0.20)
    return cv2.GaussianBlur(m, (0, 0), 5)


# ------------------------------------------------------------------ the box
class BoxLook:
    """Cardboard textures; faces seen in the first frame get their real appearance (incl. the label)."""

    def __init__(self, image, mask, center, R, size):
        h = size / 2
        self.size = size
        base = np.median(image[cv2.erode(mask.astype(np.uint8), np.ones((5, 5))) > 0], axis=0) \
            if (mask > 0).sum() > 50 else np.array((95.0, 130, 160))
        rng = np.random.default_rng(0)
        self.faces = []
        for axis, side in _FACES:
            quad = _face_quad(axis, side, h)
            e1, e2 = quad[1] - quad[0], quad[3] - quad[0]
            tw = max(int(np.linalg.norm(e1) * 900), 16)
            th = max(int(np.linalg.norm(e2) * 900), 16)
            world = quad @ R.T + center
            n = np.zeros(3)
            n[axis] = side
            nw = R @ n
            facing = nw @ (CAM_POS - world.mean(0))
            facing /= np.linalg.norm(CAM_POS - world.mean(0))
            shade0 = 0.62 + 0.30 * max(nw @ LIGHT, 0) + 0.12 * max(facing, 0)
            tex = None
            if facing > 0.15:
                uv = (world @ CAM_R.T + CAM_t)
                uv = CAM_f * uv[:, :2] / uv[:, 2:] + CAM_c
                Hm = cv2.getPerspectiveTransform(uv.astype(np.float32),
                                                 np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]]))
                tex = cv2.warpPerspective(image, Hm, (tw, th), flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                # keep clear of the silhouette edge where the table shows through
                b = 3
                tex = cv2.copyMakeBorder(tex[b:-b, b:-b], b, b, b, b, cv2.BORDER_REPLICATE)
                tex = tex / shade0
            if tex is None:
                noise = cv2.GaussianBlur(rng.normal(0, 1, (th, tw)).astype(np.float32), (0, 0), 1.2)
                tex = (base / 0.84)[None, None] + noise[..., None] * 5
                tex = tex.astype(np.float32)
                cv2.line(tex, (0, th // 2), (tw, th // 2), tuple(float(v) * 0.85 for v in base), 1)
            cv2.rectangle(tex, (0, 0), (tw - 1, th - 1), tuple(float(v) * 0.82 for v in base), 2)
            self.faces.append((quad, n, np.clip(tex, 0, 255).astype(np.float32)))

    def draw(self, view, zbuf, img, center, R):
        for quad, n, tex in self.faces:
            V = quad @ R.T + center
            nw = R @ n
            to_cam = view.pos - V.mean(0)
            if nw @ to_cam <= 0:
                continue
            uv, z = view.project(V)
            if z.min() < 0.03:
                continue
            to_cam /= np.linalg.norm(to_cam)
            s = 0.62 + 0.30 * max(nw @ LIGHT, 0) + 0.12 * max(nw @ to_cam, 0)
            cols = np.full((4, 3), 255.0 * s, np.float32)
            _raster(view, zbuf, img, uv, 1.0 / z, np.array([(0, 1, 2), (0, 2, 3)]), cols, tex,
                    np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float))


# ------------------------------------------------------------------ backgrounds
def _arm_silhouette(joints):
    """Image silhouette of the capsule arm that was fitted to the outline of the real one."""
    T = arm_fk(joints)
    m = np.zeros((H, W), np.uint8)
    for la, a, lb, b, r in CAL['arm_caps']:
        A = T[la][:3, :3] @ np.array(a) + T[la][:3, 3]
        B = T[lb][:3, :3] @ np.array(b) + T[lb][:3, 3]
        P = A + (B - A) * np.linspace(0, 1, 8)[:, None]
        Xc = P @ CAM_R.T + CAM_t
        uv = CAM_f * Xc[:, :2] / Xc[:, 2:] + CAM_c
        for i in range(7):
            th = max(int(round(2 * r * CAM_f / Xc[i, 2])), 1)
            cv2.line(m, tuple(uv[i].astype(int).tolist()), tuple(uv[i + 1].astype(int).tolist()), 1, th)
    return m


def clean_first_frame(image, box_mask, meshes0, joints0):
    """first.png without box and robot (they are re-drawn every frame)."""
    view = View(CAM_R, CAM_t, CAM_f, CAM_c, ss=1)
    zbuf = np.zeros((H, W), np.float32)
    img = np.zeros((H, W, 3), np.float32)
    draw_meshes(view, zbuf, img, meshes0)
    rob = (zbuf > 0).astype(np.uint8) | _arm_silhouette(joints0)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    near = cv2.dilate(rob, np.ones((27, 27)))
    far_y = (277.7 + 0.0374 * (np.arange(W) - 320)).astype(int)
    above = np.arange(H)[:, None] < far_y[None, :] - 1
    # anything light and colourless in front of the black curtain belongs to the arm
    bright = (hsv[:, :, 2] > 85) & (hsv[:, :, 1] < 110) & above
    lit = near & cv2.dilate(bright.astype(np.uint8), np.ones((5, 5)))
    hole = cv2.dilate(rob, np.ones((7, 7))) | lit
    # white fingertips can stick out further than the recorded angles say: remove them too
    wide = cv2.dilate(rob, np.ones((71, 71)))
    tips = wide & ((hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 90) & above).astype(np.uint8)
    hole |= cv2.dilate(tips, np.ones((17, 17))) & wide
    boxhole = cv2.dilate((box_mask > 0).astype(np.uint8), np.ones((9, 9)))
    out = image.copy()
    # curtain: its folds are vertical, so each column takes the colour it has just above the hole
    curtain = (hole > 0) & above
    fill = image.astype(np.float32)
    cols = np.nonzero(curtain.any(0))[0]
    for x in cols:
        ys = np.nonzero(curtain[:, x])[0]
        free = np.nonzero(~hole[:ys[0] + 1, x].astype(bool))[0]
        fill[ys, x] = np.median(image[free[-40:], x], axis=0) if len(free) else 8
    grain = np.random.default_rng(0).normal(0, 1.5, image.shape[:2]).astype(np.float32)[..., None]
    fill = cv2.blur(fill, (3, 9)) + grain
    out[curtain] = np.clip(fill, 0, 255).astype(np.uint8)[curtain]
    # table behind the robot: blend between the free table pixels left and right in the same row
    table = (hole > 0) & ~above & (boxhole == 0)
    for y in np.nonzero(table.any(1))[0]:
        xs = np.nonzero(table[y])[0]
        free = np.nonzero(~table[y] & (boxhole[y] == 0) & ~above[y])[0]
        if len(free):
            for c in range(3):
                out[y, xs, c] = np.interp(xs, free, image[y, free, c])
    # also remove the tape around the box, so that only white table is used to fill the hole
    bluish = ((np.abs(hsv[:, :, 0].astype(int) - 110) < 14) & (hsv[:, :, 1] > 40) & ~above).astype(np.uint8)
    boxhole |= cv2.dilate(bluish, np.ones((5, 5))) & cv2.dilate(boxhole, np.ones((45, 45)))
    rest = (boxhole > 0).astype(np.uint8)
    out = cv2.inpaint(out, rest, 5, cv2.INPAINT_TELEA)
    # redraw the blue tape square where the box covered it
    tape = np.zeros((H, W), np.uint8)
    for quad in CAL['tape']:
        P = np.c_[np.array(quad), np.full(4, TABLE_Z)]
        Xc = P @ CAM_R.T + CAM_t
        uv = CAM_f * Xc[:, :2] / Xc[:, 2:] + CAM_c
        cv2.fillConvexPoly(tape, (uv * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
    blue = (cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 0].astype(int) - 110)
    seen = (np.abs(blue) < 14) & (hsv[:, :, 1] > 120) & (tape > 128) & (box_mask == 0)
    color = np.median(image[seen], axis=0) if seen.sum() > 30 else np.array((225.0, 140, 90))
    redraw = cv2.dilate(rest | table.astype(np.uint8), np.ones((3, 3))) > 0
    al = (tape.astype(np.float32) / 255 * redraw)[..., None]
    out = (out * (1 - al) + color * al).astype(np.uint8)
    return out


def lookat(pos, target):
    fwd = target - pos
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ pos


def novel_view():
    target = np.array([0.45, -0.02, 0.22])
    az, el, dist = np.radians(-56), np.radians(29), 1.30
    pos = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    R, t = lookat(pos, target)
    return View(R, t, 600.0, (320, 255))


def _backproject(uv, z):
    """camera-image points -> world points on the plane z."""
    d = np.c_[(uv - CAM_c) / CAM_f, np.ones(len(uv))] @ CAM_R
    s = (z - CAM_POS[2]) / d[:, 2]
    return CAM_POS + s[:, None] * d


def novel_background(view, clean):
    """Table (textured from the first frame), neighbouring wooden table, curtain, frame, base."""
    vw, vh = view.w, view.h
    bgr = np.zeros((vh, vw, 3), np.uint8)
    # floor / room
    bgr[:] = (22, 20, 20)
    ys, xs = np.mgrid[0:vh, 0:vw]
    rays = np.stack([(xs - view.c[0]) / view.f, (ys - view.c[1]) / view.f, np.ones_like(xs, float)], -1) @ view.R

    def plane(axis, value, lims, colorfn):
        d = rays[..., axis]
        s = (value - view.pos[axis]) / np.where(np.abs(d) < 1e-9, 1e-9, d)
        P = view.pos + s[..., None] * rays
        others = [k for k in range(3) if k != axis]
        inside = (s > 0.05)
        for k, (lo, hi) in zip(others, lims):
            inside &= (P[..., k] >= lo) & (P[..., k] <= hi)
        return inside, P, s

    depth = np.full((vh, vw), np.inf)

    def paint(inside, s, col):
        win = inside & (s < depth)
        depth[win] = s[win]
        bgr[win] = col[win] if col.ndim == 3 else col

    # corners of the white table, taken from the image
    corners = _backproject(np.array([(213, 275.0), (452, 279.0), (600, 570.0), (55, 560.0)]), TABLE_Z)
    # black curtain with vertical folds behind the robot
    inside, P, s = plane(0, -0.45, [(-1.6, 1.6), (-0.6, 1.5)], None)
    fold = 0.5 + 0.5 * np.sin(P[..., 1] * 34 + 1.7 * np.sin(P[..., 1] * 11))
    paint(inside, s, (np.stack([30 + 34 * fold**4, 16 + 20 * fold**4, 14 + 18 * fold**4], -1)).astype(np.uint8))
    # floor
    inside, P, s = plane(2, TABLE_Z - 0.75, [(-0.45, 2.5), (-2.0, 2.0)], None)
    paint(inside, s, np.array((45, 44, 46), np.uint8))
    # wooden table on the camera's left
    inside, P, s = plane(2, TABLE_Z - 0.012, [(-0.2, 1.25), (-1.05, float(corners[[0, 3], 1].mean()) - 0.012)], None)
    grain = np.sin(P[..., 1] * 190 + 2.5 * np.sin(P[..., 0] * 9)) * 6 + np.sin(P[..., 1] * 47) * 5
    paint(inside, s, np.clip(np.stack([112 + grain, 152 + grain, 188 + grain], -1), 0, 255).astype(np.uint8))
    # white table: its texture is the first frame warped onto the table plane
    inside, P, s = plane(2, TABLE_Z, [(-0.16, 1.15), (-0.5, 0.5)], None)
    poly = corners[:, :2].astype(np.float32)
    test = P[..., :2].reshape(-1, 2)
    hull_in = np.ones(len(test), bool)
    ctr = poly.mean(0)
    for i in range(4):
        a, b = poly[i], poly[(i + 1) % 4]
        nrm = np.array([-(b - a)[1], (b - a)[0]])
        if (ctr - a) @ nrm < 0:
            nrm = -nrm
        hull_in &= (test - a) @ nrm >= 0
    inside = hull_in.reshape(vh, vw) & (s > 0.05)
    Xc = P @ CAM_R.T + CAM_t
    z = np.maximum(Xc[..., 2], 1e-3)
    mu = (CAM_f * Xc[..., 0] / z + CAM_c[0]).astype(np.float32)
    mv = (CAM_f * Xc[..., 1] / z + CAM_c[1]).astype(np.float32)
    tex = cv2.remap(clean, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    seen = (mu >= 2) & (mu < W - 3) & (mv >= 279) & (mv < H - 3)
    plain = np.median(clean[300:470, 150:250].reshape(-1, 3), axis=0).astype(np.uint8)
    tex[~seen] = plain
    paint(inside, s, tex)
    return bgr, depth


def static_meshes():
    """Scenery that stands on the table (for the novel view)."""
    out = []

    def add(mesh, color, shiny=0.2):
        out.append((mesh[0], mesh[1], mesh[2], np.array(color, np.float32), shiny, False))

    # aluminium frame on the camera's right
    for x in (-0.25, 0.75):
        add(_box_mesh((x, 0.56, TABLE_Z + 0.02), np.array((0.02, 0.02, 0.40))), (185, 182, 178), 0.5)
    add(_box_mesh((0.25, 0.56, TABLE_Z - 0.01), np.array((0.55, 0.025, 0.025))), (175, 172, 168), 0.5)
    add(_box_mesh((0.25, 0.56, TABLE_Z + 0.42), np.array((0.52, 0.02, 0.02))), (175, 172, 168), 0.5)
    add(_box_mesh((0.02, 0.63, TABLE_Z + 0.02), np.array((0.10, 0.05, 0.05))), (150, 148, 146), 0.3)
    add(_cylinder_mesh((0.02, 0.63, TABLE_Z + 0.07), (0.02, 0.63, TABLE_Z + 0.09), 0.015), (40, 40, 200), 0.3)
    return out


def finish(img, view):
    return cv2.resize(img, (view.w // view.ss, view.h // view.ss), interpolation=cv2.INTER_AREA)


def render_videos(out_dir, image, box_mask, rob, rows, box_p, box_R, size, hand_hist, start, P, writer):
    """writer(path) -> object with send(rgb_frame) and close()."""
    parts = robot_parts()
    hand_off = np.array([P['off_x'], P['off_y'], P['off_z']])
    world_off = np.array([P['wx'], P['wy'], P['wz']])
    c0, R0 = start
    cam = View(CAM_R, CAM_t, CAM_f, CAM_c)

    def meshes_at(k):
        r = rows[k]
        return robot_meshes(parts, rob['joints'][r], rob['hand'][r], rob['hand_rot'][r], hand_hist[k],
                            hand_off, world_off)

    meshes0 = meshes_at(0)
    plate = _box_mesh((0.0, 0.0, TABLE_Z + 0.003), np.array((0.095, 0.095, 0.003)))
    plate = (plate[0], plate[1], plate[2], np.array((118, 116, 112), np.float32), 0.3, False)
    look = BoxLook(image, box_mask, c0, R0, size)
    clean = clean_first_frame(image, box_mask, meshes0, rob['joints'][rows[0]])
    nov = novel_view()
    nbg, _ = novel_background(nov, clean)
    nstatic = static_meshes()
    # the scenery does not move: draw it once
    sz = np.zeros((nov.h, nov.w), np.float32)
    nimg = nbg.astype(np.float32)
    draw_meshes(nov, sz, nimg, nstatic)
    nbg = np.clip(nimg, 0, 255).astype(np.uint8)
    static_z = sz

    big_cam = cv2.resize(clean, (cam.w, cam.h), interpolation=cv2.INTER_LINEAR)
    table_far = 277.7 + 0.0374 * (np.arange(W) - 320)
    table_rows = (np.arange(H)[:, None] > table_far[None, :]).astype(np.float32)

    outs = {'camera': writer(f'{out_dir}/camera.mp4'), 'novel': writer(f'{out_dir}/novel.mp4')}
    cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * size / 2
    for k in range(len(box_p)):
        meshes = meshes_at(k) + [plate]
        bpts = cube @ box_R[k].T + box_p[k]
        for name, view, bg, z0 in (('camera', cam, big_cam, None), ('novel', nov, nbg, static_z)):
            shadow = shadow_mask(view, meshes, bpts)
            if name == 'camera':
                shadow = shadow * table_rows
            else:
                shadow = shadow * (cv2.resize(nbg, (W, H)).mean(2) > 90)
            sh = cv2.resize(shadow, (view.w, view.h), interpolation=cv2.INTER_LINEAR)
            img = bg.astype(np.float32) * (1 - sh[..., None])
            zbuf = np.zeros((view.h, view.w), np.float32) if z0 is None else z0.copy()
            look.draw(view, zbuf, img, box_p[k], box_R[k])
            draw_meshes(view, zbuf, img, meshes)
            frame = finish(np.clip(img, 0, 255).astype(np.uint8), view)
            outs[name].send(frame[:, :, ::-1])
    for o in outs.values():
        o.close()
