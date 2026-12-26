"""Rasterising the scene: band masks and the videos."""
import numpy as np
import cv2
import scene
import physics
import robotmodel

BAND_HALF = 0.0007           # half thickness used for drawing the masks (m)


class Camera:
    def __init__(self, project, pos):
        self.project, self.pos = project, pos


def real_camera():
    return Camera(scene.project, scene.CAM_POS)


def band_triangles(X, half=BAND_HALF):
    """X: (n, lanes, 3) -> thin solid ribbon as triangles (m,3,3) and a face type (0 broad face, 1 rim)."""
    n, nl, _ = X.shape
    tang = np.roll(X, -1, 0) - np.roll(X, 1, 0)
    wid = X[:, -1] - X[:, 0]
    nrm = np.cross(tang.mean(1), wid)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    A = X + half * nrm[:, None, :]
    B = X - half * nrm[:, None, :]
    j = np.roll(np.arange(n), -1)

    def quads(p, q, r, s):
        return np.concatenate([np.stack([p, q, r], -2).reshape(-1, 3, 3), np.stack([p, r, s], -2).reshape(-1, 3, 3)])

    T = [quads(A[:, :-1], A[j, :-1], A[j, 1:], A[:, 1:]),
         quads(B[:, :-1], B[j, :-1], B[j, 1:], B[:, 1:])]
    R = [quads(A[:, 0], A[j, 0], B[j, 0], B[:, 0]),
         quads(A[:, -1], A[j, -1], B[j, -1], B[:, -1])]
    T, R = np.concatenate(T), np.concatenate(R)
    return np.concatenate([T, R]), np.r_[np.zeros(len(T), int), np.ones(len(R), int)]


def raster(cam, T, ids, zbuf, idbuf, grow=None):
    """Draw world triangles T (m,3,3) with integer ids into the buffers."""
    if not len(T):
        return
    uv, depth = cam.project(T.reshape(-1, 3))
    ok = (depth.reshape(-1, 3) > 0.02).all(1)
    V = np.empty((len(T), 3, 3))
    V[..., :2] = uv.reshape(-1, 3, 2)
    V[..., 2] = 1.0 / np.where(depth > 0.02, depth, 1.0).reshape(-1, 3)
    V = np.ascontiguousarray(V[ok])
    ids = np.ascontiguousarray(np.asarray(ids)[ok], np.int32)
    g = None if grow is None else np.ascontiguousarray(np.broadcast_to(grow, ok.shape)[ok], float)
    h, w = zbuf.shape
    import ctypes as ct
    physics.engine().rasterize(len(V), physics._dp(V), physics._ip(ids), None if g is None else physics._dp(g),
                               w, h, zbuf.ctypes.data_as(ct.POINTER(ct.c_float)), physics._ip(idbuf))


def pin_mesh(p=None, seg=24):
    """Triangles of the three pins."""
    tris = []
    a = np.arange(seg + 1) * 2 * np.pi / seg
    for base, end in scene.pin_segments(p):
        length = np.linalg.norm(end - base)
        u = (end - base) / length
        e1 = np.cross(u, [0, 0, 1.0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        ring = lambda s, r: base + s * u + r * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
        stem = length - scene.PIN_CAP_LEN
        prof = [(0, scene.PIN_R), (stem, scene.PIN_R), (stem, scene.PIN_CAP_R), (length, scene.PIN_CAP_R), (length, 0)]
        for (s0, r0), (s1, r1) in zip(prof[:-1], prof[1:]):
            p, q = ring(s0, r0), ring(s1, r1)
            tris.append(np.stack([p[:-1], p[1:], q[1:]], 1))
            tris.append(np.stack([p[:-1], q[1:], q[:-1]], 1))
    return np.concatenate(tris)


class MaskRenderer:
    """Visible part of the band in the recorded camera."""

    def __init__(self, motion, times, p=None, boxes=None):
        self.cam = real_camera()
        S = robotmodel.solids(boxes or robotmodel.BOXES)
        pins = pin_mesh(scene.seen_pins(p) if p else None)
        self.z = []
        cache = {}
        for t in times:
            k = int(round(max(t + scene.DELAY, 0) / motion.step))
            pose = motion.traj[min(k, len(motion.traj) - 1)]
            key = pose.tobytes()
            if key not in cache:
                zb = np.zeros((scene.H_IMG, scene.W), np.float32)
                ib = np.zeros((scene.H_IMG, scene.W), np.int32)
                T = np.concatenate([robotmodel.world_triangles(S, pose)[0], pins])
                raster(self.cam, T, np.ones(len(T), np.int32), zb, ib)
                cache[key] = zb
            self.z.append(cache[key])

    def masks(self, X, frames=None, half=BAND_HALF, grow=0.0):
        frames = range(len(X)) if frames is None else frames
        out = np.zeros((len(frames), scene.H_IMG, scene.W), bool)
        for o, i in enumerate(frames):
            T, _ = band_triangles(X[i], half)
            zb = self.z[i].copy()
            ib = np.zeros((scene.H_IMG, scene.W), np.int32)
            raster(self.cam, T, np.full(len(T), 2), zb, ib, grow=grow)
            out[o] = ib == 2
        return out
