"""Convex shapes, forward kinematics and the pinhole camera."""
import os, ctypes
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R

# joint axes and link offsets of the WidowX AI (they reproduce hand/hand_rot of the data to 1e-15 m)
AXES = [(0,0,1),(0,1,0),(0,-1,0),(0,-1,0),(0,0,-1),(1,0,0)]
OFFS = [(0,0,0.05725),(0.02,0,0.04625),(-0.264,0,0),(0.245,0,0.06),(0.06775,0,0),(0.02895,0,0)]
EE_X = 0.156062

def rot_axis(a, th):
    c, s = np.cos(th), np.sin(th)
    x, y, z = a
    return np.array([[c+x*x*(1-c), x*y*(1-c)-z*s, x*z*(1-c)+y*s],
                     [y*x*(1-c)+z*s, c+y*y*(1-c), y*z*(1-c)-x*s],
                     [z*x*(1-c)-y*s, z*y*(1-c)+x*s, c+z*z*(1-c)]])

def link_poses(q):
    """world (arm base) pose (R, p) of the frames 0..6 for one joint vector"""
    Rm, p = np.eye(3), np.zeros(3)
    out = [(Rm, p)]
    for a, o, th in zip(AXES, OFFS, q):
        p = p + Rm @ o
        Rm = Rm @ rot_axis(a, th)
        out.append((Rm, p))
    return out

def hull(verts):
    """(verts, triangles with outward winding) of the convex hull"""
    v = np.asarray(verts, float)
    h = ConvexHull(v)
    keep = np.unique(h.simplices)
    remap = -np.ones(len(v), int); remap[keep] = np.arange(len(keep))
    F = remap[h.simplices]
    V = v[keep]
    c = V.mean(0)
    n = np.cross(V[F[:,1]]-V[F[:,0]], V[F[:,2]]-V[F[:,0]])
    flip = np.einsum('ij,ij->i', n, V[F[:,0]]-c) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F

def box(center, size, rot=None):
    s = np.array(size, float)/2
    v = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)]) * s
    if rot is not None: v = v @ np.asarray(rot).T
    return v + center

def cyl(center, axis, radius, length, n=14):
    a = np.array(axis, float); a /= np.linalg.norm(a)
    u = np.cross(a, [0,0,1] if abs(a[2]) < 0.9 else [1,0,0]); u /= np.linalg.norm(u)
    w = np.cross(a, u)
    th = np.linspace(0, 2*np.pi, n, endpoint=False)
    ring = radius*(np.cos(th)[:,None]*u + np.sin(th)[:,None]*w)
    return np.vstack([ring - a*length/2, ring + a*length/2]) + center

class Camera:
    def __init__(self, f, C, rotvec, cx=320.0, cy=240.0, k1=0.0):
        self.f, self.C, self.cx, self.cy, self.k1 = f, np.asarray(C, float), cx, cy, k1
        self.R = R.from_rotvec(rotvec).as_matrix()   # world -> camera (x right, y down, z forward)
    def project(self, X):
        Xc = (X - self.C) @ self.R.T
        z = Xc[..., 2]
        xy = Xc[..., :2]/z[..., None]
        if self.k1:                                      # radial distortion
            r2 = np.minimum((xy**2).sum(-1, keepdims=True), 1.5)
            xy = xy*(1 + self.k1*r2)
        uv = self.f*xy + [self.cx, self.cy]
        return uv, z

# ---------------- rasterizer ----------------
_lib = None
def _load():
    global _lib
    if _lib is None:
        try:
            lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rast.so'))
            f = np.ctypeslib.ndpointer(np.float32, flags='C')
            i = np.ctypeslib.ndpointer(np.int32, flags='C')
            lib.raster.argtypes = [ctypes.c_int, f, i, ctypes.c_int, ctypes.c_int, f, i]
            lib.raster.restype = None
            _lib = lib
        except OSError:
            _lib = False
    return _lib

def raster(tri_uv, tri_z, ids, W, H, zb=None, out=None):
    """tri_uv (n,3,2), tri_z (n,3) depth, ids (n,). Returns (inverse depth buffer, id buffer, -1 = empty)."""
    if zb is None: zb = np.zeros((H, W), np.float32)
    if out is None: out = -np.ones((H, W), np.int32)
    keep = (tri_z > 0.03).all(1)
    tri_uv, tri_z, ids = tri_uv[keep], tri_z[keep], ids[keep]
    P = np.empty((len(ids), 3, 3), np.float32)
    P[..., :2] = tri_uv
    P[..., 2] = 1.0/tri_z
    ids = np.ascontiguousarray(ids, np.int32)
    lib = _load()
    if lib:
        lib.raster(len(ids), P, ids, W, H, zb, out)
    else:
        _raster_py(P, ids, W, H, zb, out)
    return zb, out

def _raster_py(P, ids, W, H, zb, out):
    for p, i in zip(P, ids):
        (ax,ay,az),(bx,by,bz),(cx,cy,cz) = p
        area = (bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        if abs(area) < 1e-9: continue
        x0, x1 = max(int(np.floor(min(ax,bx,cx)-.5)), 0), min(int(np.ceil(max(ax,bx,cx)-.5)), W-1)
        y0, y1 = max(int(np.floor(min(ay,by,cy)-.5)), 0), min(int(np.ceil(max(ay,by,cy)-.5)), H-1)
        if x1 < x0 or y1 < y0: continue
        px = np.arange(x0, x1+1)+.5; py = (np.arange(y0, y1+1)+.5)[:, None]
        w0 = ((cx-bx)*(py-by)-(cy-by)*(px-bx))/area
        w1 = ((ax-cx)*(py-cy)-(ay-cy)*(px-cx))/area
        w2 = 1-w0-w1
        iz = w0*az+w1*bz+w2*cz
        z = zb[y0:y1+1, x0:x1+1]
        m = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5) & (iz > z)
        z[m] = iz[m]
        out[y0:y1+1, x0:x1+1][m] = i
