"""Software renderer (own rasterizer, no OpenGL): camera.mp4 and novel.mp4."""
import os
import numpy as np
from robot import finger_side
import cv2
import imageio_ffmpeg
from scipy.spatial.transform import Rotation as R
from geom import Camera, hull, box, cyl, raster, link_poses

HERE = os.path.dirname(os.path.abspath(__file__))
LIGHT = np.array([0.45, 0.20, 0.87]); LIGHT /= np.linalg.norm(LIGHT)   # towards the lamp
SS = 2                                                                  # supersampling

# colours are BGR
FOAM = np.array([252, 250, 240.]); ROBOT = np.array([29, 25, 19.]); WOOD_HOLE = np.array([70, 95, 135.])
RAIL = np.array([30, 27, 24.]); CURTAIN = np.array([16, 11, 5.])

def look_at(C, target, f, w=640, h=480):
    fwd = np.asarray(target, float)-C; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return Camera(f, C, R.from_matrix(np.stack([right, down, fwd])).as_rotvec(), w/2, h/2)

class Mesh:
    """triangle soup with one colour per triangle"""
    def __init__(self):
        self.V, self.col, self.kind = [], [], []
    def add(self, verts, faces, color, kind=0):
        self.V.append(verts[faces]); self.col.append(np.tile(color, (len(faces), 1))); self.kind.append(np.full(len(faces), kind))
    def arrays(self):
        return np.vstack(self.V), np.vstack(self.col), np.concatenate(self.kind)

def shade(T, col, ambient, diffuse, eye):
    n = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15
    lam = np.clip(n @ LIGHT, 0, None)
    return col*(ambient + diffuse*lam)[:, None], n

def foam_mesh(sc, pos, mat):
    m = Mesh()
    B = sc.P['box']; H = B['H']; W = B['W']
    off = 0
    n = np.array([0, 0, 0])
    for lo, hi, name in sc.parts:
        v, f = hull(box((lo+hi)/2, hi-lo))
        tint = FOAM*(0.975 if name in ('panel', 'plate') else 1.0)
        m.add(v @ mat.T + pos, f, tint)
    # the two slots through the plate show the wood underneath
    z = B['hb'] - H/2
    for s in (-1, 1):
        x0, x1 = B['pw'] - 0.001, B['pw'] + 0.017
        v, f = hull(box((s*(x0+x1)/2, -0.062, z), (x1-x0, 0.058, 0.0015)))
        m.add(v @ mat.T + pos, f, WOOD_HOLE)
    return m

def leds(img, sc, cam, ql, qr, zb_scale=SS):
    """the green status light on each wrist, drawn only where the robot is in front"""
    for arm, q in (('left', ql), ('right', qr)):
        Rb, pb = sc.base[arm]; Rm, pm = link_poses(q)[6]
        p = Rb @ (Rm @ np.array((0.02, 0.0, 0.036)) + pm) + pb
        up = Rb @ Rm[:, 2]
        if up @ (cam.C - p) <= 0: continue
        uv, z = cam.project(p[None])
        cv2.circle(img, tuple(np.round(uv[0]*zb_scale).astype(int)), SS+1, (170, 255, 140), -1, cv2.LINE_AA)

def bevel(V, F):
    """rounded-looking edges for the box-shaped links (drawing only, the contact shapes are unchanged)"""
    if len(V) != 8:
        return V, F
    lo, hi = V.min(0), V.max(0)
    if not np.all(np.isclose(V, lo) | np.isclose(V, hi)):
        return V, F
    c = 0.22*(hi-lo).min()
    pts = []
    for p in V:
        inward = np.where(np.isclose(p, lo), c, -c)
        for k in range(3):
            q = p + inward; q[k] = p[k]
            pts.append(q)
    return hull(np.array(pts))

def robot_mesh(sc, ql, qr):
    if not hasattr(sc, '_drawn'):
        sc._drawn = [bevel(V, F) for _, _, (V, F) in sc.shapes]
    m = Mesh()
    poses = {arm: link_poses(q) for arm, q in (('left', ql), ('right', qr))}
    for arm in ('left', 'right'):
        Rb, pb = sc.base[arm]
        for (frame, name, _), (V, F) in zip(sc.shapes, sc._drawn):
            Rm, pm = poses[arm][frame]
            q = ql if arm == 'left' else qr
            if len(q) > 6 and finger_side(name):
                V = V + (0.0, finger_side(name)*q[6], 0.0)
            col = ROBOT*(1.3 if name in ('body', 'carriage', 'wrist2') else 1.0)
            if name.startswith(('wmotor', 'elbow', 'shoulder')):
                col = ROBOT*1.5
            m.add((V @ Rm.T + pm) @ Rb.T + pb, F, col, kind=1)
    return m

def shadow_mask(T, cam, zt, size):
    """project the geometry onto the table along the light and rasterize it in the view"""
    P = T - LIGHT*((T[..., 2:3]-zt)/LIGHT[2])
    P[..., 2] = zt
    uv, z = cam.project(P)
    w, h = size
    _, ids = raster(uv, z, np.zeros(len(T), np.int32), w, h)
    return (ids >= 0).astype(np.float32)

def foam_tone(col, base, n, kind):
    """foam scatters light: shaded faces stay bright and turn bluish (kind 0 = foam)"""
    lam = np.clip(n @ LIGHT, 0, 1)[:, None]
    tone = np.array([226, 208, 176.]) + lam*(np.array([255, 253, 246.]) - np.array([226, 208, 176.]))
    return np.where((kind == 0)[:, None], tone*base/np.maximum(FOAM, 1), col)

def gloss(col, n, T, kind, eye):
    """a soft highlight on the black robot parts"""
    v = eye - T.mean(1); v /= np.linalg.norm(v, axis=1)[:, None]
    half = v + LIGHT; half /= np.linalg.norm(half, axis=1)[:, None]
    spec = np.clip((n*half).sum(1), 0, 1)**12
    return col + (20*spec*(kind == 1))[:, None]

def draw(img, meshes_T, meshes_col, cam, zb=None, ambient=0.62, diffuse=0.48, kind=None):
    """paint flat-shaded triangles over img (float BGR at supersampled size)"""
    h, w = img.shape[:2]
    col, n = shade(meshes_T, meshes_col, ambient, diffuse, cam.C)
    if kind is not None:
        col = gloss(foam_tone(col, meshes_col, n, kind), n, meshes_T, kind, cam.C)
    uv, z = cam.project(meshes_T)
    zb, ids = raster(uv*SS, z, np.arange(len(meshes_T), dtype=np.int32), w, h, zb)
    m = ids >= 0
    img[m] = np.clip(col[ids[m]], 0, 255)
    return m

def cables(img, sc, cam, ql, qr):
    """the loose camera/motor cables at the wrists (visual only)"""
    for arm, q in (('left', ql), ('right', qr)):
        Rb, pb = sc.base[arm]; lp = link_poses(q)
        def w(f, p): Rm, pm = lp[f]; return Rb @ (Rm @ np.array(p) + pm) + pb
        ctrl = [w(6, (0.045, 0.03, 0.035)), w(6, (0.075, 0.075, 0.075)), w(5, (-0.02, 0.05, 0.11)), w(4, (0.0, 0.01, 0.045))]
        s = np.linspace(0, 1, 24)[:, None]
        pts = ((1-s)**3*ctrl[0] + 3*(1-s)**2*s*ctrl[1] + 3*(1-s)*s**2*ctrl[2] + s**3*ctrl[3])
        uv, z = cam.project(pts)
        cv2.polylines(img, [np.round(uv*SS*4).astype(np.int32)], False, (22, 19, 15), 2*SS, cv2.LINE_AA, shift=2)

# ------------------------------------------------------------- camera view
class CameraView:
    def __init__(self, sc, first, mask_foam, joints0):
        self.sc = sc
        plate = cv2.imread(os.path.join(HERE, 'plate.jpg')).astype(np.float32)
        # match the exposure of this recording on everything that is static in the first frame
        busy = (sc.robot_depth(*joints0) > 0) | mask_foam
        busy = cv2.dilate(busy.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
        lit = (~busy) & (plate.mean(2) > 60) & (first.mean(2) < 245)
        if lit.sum() > 1000:
            gain = np.median(first[lit].astype(np.float32)/np.maximum(plate[lit], 1), 0)
            plate = np.clip(plate*np.clip(gain, 0.7, 1.4), 0, 255)
        # outside the moving area use the first frame itself
        soft = cv2.GaussianBlur(busy.astype(np.float32), (21, 21), 0)[..., None]
        soft = np.maximum(soft, busy[..., None])
        bg = first*(1-soft) + plate*soft
        self.bg = cv2.resize(bg.astype(np.float32), (640*SS, 480*SS), interpolation=cv2.INTER_CUBIC)
        table = np.zeros((480*SS, 640*SS), np.uint8)
        c = np.array([(x, y, sc.zt) for x, y in ((-0.12, -0.34), (1.05, -0.32), (1.04, 0.38), (-0.12, 0.37))])
        uv, _ = sc.cam.project(c)
        cv2.fillConvexPoly(table, np.round(uv*SS).astype(np.int32), 1)
        self.table = table.astype(np.float32)

    def frame(self, pos, mat, ql, qr):
        sc = self.sc; cam = sc.cam
        fm, rm = foam_mesh(sc, pos, mat), robot_mesh(sc, ql, qr)
        Tf, cf, kf = fm.arrays(); Tr, cr, kr = rm.arrays()
        T, col, kind = np.vstack([Tf, Tr]), np.vstack([cf, cr]), np.concatenate([kf, kr])
        img = self.bg.copy()
        sh = shadow_mask(T, _scaled(cam), sc.zt, (640*SS, 480*SS))
        sh = cv2.GaussianBlur(sh, (0, 0), 3*SS)*self.table
        img *= 1 - 0.38*sh[..., None]
        draw(img, T, col, cam, kind=kind)
        cables(img, sc, cam, ql, qr)
        leds(img, sc, cam, ql, qr)
        out = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
        return np.clip(out, 0, 255).astype(np.uint8)

def _scaled(cam):
    c = Camera.__new__(Camera)
    c.f, c.C, c.R, c.cx, c.cy, c.k1 = cam.f*SS, cam.C, cam.R, cam.cx*SS, cam.cy*SS, cam.k1
    return c

# ------------------------------------------------------------- novel view
TABLE = (-0.13, 1.06, -0.36, 0.385)          # x0 x1 y0 y1 of the table top

class NovelView:
    def __init__(self, sc):
        self.sc = sc
        zt = sc.zt
        self.cam = look_at(np.array([-0.22, -0.78, 0.66]), (0.46, 0.02, 0.07), 600.0)
        # table texture: the plate rectified onto the table plane, rails painted out
        x0, x1, y0, y1 = TABLE
        self.res = 600
        xs = x0 + (np.arange(int((x1-x0)*self.res))+0.5)/self.res
        ys = y1 - (np.arange(int((y1-y0)*self.res))+0.5)/self.res
        X, Y = np.meshgrid(xs, ys)
        uv, _ = sc.cam.project(np.stack([X, Y, np.full_like(X, zt)], -1))
        plate = cv2.imread(os.path.join(HERE, 'plate.jpg'))
        tex = cv2.remap(plate, (uv[..., 0]-0.5).astype(np.float32), (uv[..., 1]-0.5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        # keep wood only: take the clean middle of the table and mirror it outwards over the parts
        # hidden by the frame and the arm mounts, which are modelled in 3-D instead
        def px(x): return int((x-x0)*self.res)
        def py(y): return int((y1-y)*self.res)
        core = tex[py(0.335):py(-0.325), px(0.095):px(0.865)]
        self.tex = np.pad(core, ((py(0.335), tex.shape[0]-py(-0.325)), (px(0.095), tex.shape[1]-px(0.865)), (0, 0)), 'reflect')
        self.static = self._static()

    def _static(self):
        sc = self.sc; zt = sc.zt
        m = Mesh()
        def b(c, s, color): v, f = hull(box(c, s)); m.add(v, f, color)
        x0, x1, y0, y1 = TABLE
        # table slab below the textured top
        b(((x0+x1)/2, (y0+y1)/2, zt-0.0165), (x1-x0, y1-y0, 0.032), np.array([95, 135, 175.]))
        # aluminium frame on the table
        for x in (0.035, 0.065, 0.895, 0.925):
            b((x, 0.005, zt+0.01), (0.018, 0.72, 0.02), RAIL)
        for y in (0.362, -0.345):
            b((0.48, y, zt+0.012), (0.92, 0.022, 0.024), RAIL)
        for x in (0.05, 0.33, 0.57, 0.91):
            b((x, 0.368, zt+0.045), (0.016, 0.018, 0.07), RAIL)
        # arm mounting posts
        for x in (-0.0, 0.9):
            b((x, 0.0, (zt-0.001)/2), (0.13, 0.14, max(0.002, -zt)), RAIL)
        # white sheet behind/under the table and the dark curtain
        b((0.5, 0.05, zt-0.075), (1.55, 1.05, 0.02), np.array([222, 208, 140.]))
        b((0.5, 0.80, zt+0.25), (3.0, 0.02, 0.9), CURTAIN*1.4)
        b((-0.75, 0.2, zt+0.25), (0.02, 1.3, 0.9), CURTAIN)
        b((1.75, 0.2, zt+0.25), (0.02, 1.3, 0.9), CURTAIN)
        b((0.5, 0.0, zt-0.12), (3.2, 2.4, 0.02), CURTAIN*1.8)
        # hazard-striped marker behind the table
        for i in range(8):
            b((0.78+0.022*i, 0.50, zt+0.05), (0.022, 0.02, 0.09), np.array([60, 200, 235.]) if i % 2 == 0 else RAIL)
        return m.arrays()

    def frame(self, pos, mat, ql, qr):
        sc = self.sc; cam = self.cam; zt = sc.zt
        w, h = 640*SS, 480*SS
        img = np.zeros((h, w, 3), np.float32) + CURTAIN.astype(np.float32)
        Ts, cs, _ = self.static
        zb = np.zeros((h, w), np.float32)
        col, _ = shade(Ts, cs, 0.72, 0.36, cam.C)
        uv, z = cam.project(Ts)
        zb, ids = raster(uv*SS, z, np.arange(len(Ts), dtype=np.int32), w, h, zb)
        m = ids >= 0
        img[m] = np.clip(col[ids[m]], 0, 255)
        # textured table top
        x0, x1, y0, y1 = TABLE
        quad = np.array([[x0, y0, zt], [x1, y0, zt], [x1, y1, zt], [x0, y1, zt]])
        # subdivide so that triangles behind the image plane cannot occur
        top = quad[[[0, 1, 2], [0, 2, 3]]]
        quv, qz = cam.project(top)
        zq = np.zeros((h, w), np.float32)
        zq, qid = raster(quv*SS, qz, np.zeros(2, np.int32), w, h, zq)
        mt = (qid >= 0) & (zq >= zb*0.999)
        if not hasattr(self, '_map'):
            u, v = np.meshgrid((np.arange(w)+0.5)/SS, (np.arange(h)+0.5)/SS)
            d = np.stack([(u-cam.cx)/cam.f, (v-cam.cy)/cam.f, np.ones_like(u)], -1) @ cam.R
            t = (zt - cam.C[2])/d[..., 2]
            P = cam.C + d*t[..., None]
            self._map = (((P[..., 0]-x0)*self.res-0.5).astype(np.float32), ((y1-P[..., 1])*self.res-0.5).astype(np.float32))
        samp = cv2.remap(self.tex, self._map[0], self._map[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img[mt] = samp[mt]
        zb[mt] = zq[mt]
        fm, rm = foam_mesh(sc, pos, mat), robot_mesh(sc, ql, qr)
        Tf, cf, kf = fm.arrays(); Tr, cr, kr = rm.arrays()
        T, c, kind = np.vstack([Tf, Tr]), np.vstack([cf, cr]), np.concatenate([kf, kr])
        sh = shadow_mask(T, _scaled(cam), zt, (w, h))
        sh = cv2.GaussianBlur(sh, (0, 0), 2.5*SS)*mt
        img *= 1 - 0.36*sh[..., None]
        col, n = shade(T, c, 0.62, 0.46, cam.C)
        col = foam_tone(col, c, n, kind)*np.where(kind == 1, 1.3, 0.97)[:, None]
        col = gloss(col, n, T, kind, cam.C)
        uv, z = cam.project(T)
        _, ids = raster(uv*SS, z, np.arange(len(T), dtype=np.int32), w, h, zb)
        mm = ids >= 0
        img[mm] = np.clip(col[ids[mm]], 0, 255)
        leds(img, sc, cam, ql, qr)
        out = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
        return np.clip(out, 0, 255).astype(np.uint8)

def write_video(path, frames, fps=10):
    wr = imageio_ffmpeg.write_frames(path, (640, 480), pix_fmt_in='bgr24', fps=fps, codec='libx264',
                                     output_params=['-crf', '20', '-preset', 'veryfast', '-threads', '1'], macro_block_size=16)
    wr.send(None)
    for f in frames:
        wr.send(np.ascontiguousarray(f))
    wr.close()

def render(sc, out_dir, first, mask_foam, robot, pos, rot):
    ql, qr = robot['joints_left'], robot['joints_right']
    cv = CameraView(sc, first, mask_foam, (ql[0], qr[0]))
    write_video(os.path.join(out_dir, 'camera.mp4'), (cv.frame(pos[k], rot[k], ql[k], qr[k]) for k in range(len(pos))))
    nv = NovelView(sc)
    write_video(os.path.join(out_dir, 'novel.mp4'), (nv.frame(pos[k], rot[k], ql[k], qr[k]) for k in range(len(pos))))
