"""Python side of the engine: samples contact points, drives engine.so along the recorded joints.
The arms are purely kinematic; the foam piece moves only through the forces computed in engine.c."""
import os, ctypes, subprocess
import numpy as np
from scipy.interpolate import CubicSpline
from geom import AXES, OFFS
from robot import finger_side

HERE = os.path.dirname(os.path.abspath(__file__))
_d = np.ctypeslib.ndpointer(np.float64, flags='C')
_i = np.ctypeslib.ndpointer(np.int32, flags='C')

def _load():
    path = os.environ.get('ENGINE_SO') or os.path.join(HERE, 'engine.so')
    try:
        lib = ctypes.CDLL(path)
    except OSError:                                   # other machine: build it from source
        path = os.path.join('/tmp', 'foam_engine_%d.so' % os.getpid())
        subprocess.check_call(['gcc', '-O3', '-ffast-math', '-fno-finite-math-only', '-shared', '-fPIC',
                               '-o', path, os.path.join(HERE, 'engine.c'), '-lm'])
        lib = ctypes.CDLL(path)
    lib.simulate.restype = ctypes.c_int
    lib.simulate.argtypes = [ctypes.c_int, ctypes.c_double, _d, _d, _d, _d, ctypes.c_int, _i, _i, _i, _i, _d, _d, _d,
                             ctypes.c_int, _d, ctypes.c_int, _d, _d, _d, ctypes.c_int, _i, _d, _d, _d]
    lib.set_gripper.restype = None
    lib.set_gripper.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return lib
_LIB = None

def _sample_hull(V, F, h):
    pts, ar = [], []
    for tri in F:
        a, b, c = V[tri]
        A = 0.5*np.linalg.norm(np.cross(b-a, c-a))
        n = max(1, int(np.ceil(max(np.linalg.norm(b-a), np.linalg.norm(c-b), np.linalg.norm(a-c))/h)))
        ij = np.array([(i, j) for i in range(n+1) for j in range(n+1-i)], float)/n
        p = a + ij[:, :1]*(b-a) + ij[:, 1:]*(c-a)
        pts.append(p); ar.append(np.full(len(p), A/len(p)))
    pts, ar = np.vstack(pts), np.concatenate(ar)
    # thin triangles are oversampled: merge points closer than 0.6 h
    key = np.round(pts/(0.6*h)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    A = np.bincount(inv, ar)
    P = np.stack([np.bincount(inv, pts[:, k]*ar)/np.maximum(A, 1e-12) for k in range(3)], 1)
    # keep real surface points (nearest original sample), so tips and edges stay sharp
    best = np.zeros(len(A), int)
    dist = np.linalg.norm(pts - P[inv], axis=1)
    order = np.argsort(-dist)
    best[inv[order]] = order
    return pts[best], A

def _inside_hull(P, V, F, eps=1e-4):
    n = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    return (((P[:, None] - V[F[:, 0]][None])*n[None]).sum(-1) < -eps).all(1)

def material(name):
    if name.startswith(('finger', 'tip')): return 0
    if name.startswith(('knob', 'stalk')): return 1
    return 2

class ArmPoints:
    def __init__(self, shapes, h=0.006):
        arm, frame, start, mat, sph, pts, area, side = [], [], [0], [], [], [], [], []
        for a in (0, 1):
            for j, (f, n, (V, F)) in enumerate(shapes):
                if f < 3: continue
                p, A = _sample_hull(V, F, h)
                for j2, (f2, n2, (V2, F2)) in enumerate(shapes):
                    if j2 != j and f2 == f:
                        keep = ~_inside_hull(p, V2, F2, 1e-3)
                        p, A = p[keep], A[keep]
                if not len(p): continue
                c = (p.max(0)+p.min(0))/2
                arm.append(a); frame.append(f); mat.append(material(n)); start.append(start[-1]+len(p))
                side.append(finger_side(n))
                sph.append([*c, np.linalg.norm(p-c, axis=1).max()+1e-4])
                pts.append(p); area.append(A)
        I = lambda v: np.ascontiguousarray(v, np.int32)
        D = lambda v: np.ascontiguousarray(v, np.float64)
        self.arm, self.frame, self.start, self.mat = I(arm), I(frame), I(start), I(mat)
        self.side = I(side)
        self.sph, self.pts, self.area = D(sph), D(np.vstack(pts)), D(np.concatenate(area))

def table_points(parts, spacing=0.035):
    """points on every exposed face: (position, outward normal, area weight), for contact with the table"""
    out = []
    for i, (lo, hi, _) in enumerate(parts):
        for ax in range(3):
            u, v = [k for k in range(3) if k != ax]
            for side, val in ((-1, lo[ax]), (1, hi[ax])):
                gu = np.linspace(lo[u], hi[u], max(2, int(np.ceil((hi[u]-lo[u])/spacing))+1))
                gv = np.linspace(lo[v], hi[v], max(2, int(np.ceil((hi[v]-lo[v])/spacing))+1))
                area = (hi[u]-lo[u])*(hi[v]-lo[v])/(len(gu)*len(gv))
                for a in gu:
                    for b in gv:
                        p = np.zeros(3); p[ax], p[u], p[v] = val, a, b
                        n = np.zeros(3); n[ax] = side
                        q = p + 1e-5*n
                        q[u] += 1e-5*np.sign((lo[u]+hi[u])/2-q[u]); q[v] += 1e-5*np.sign((lo[v]+hi[v])/2-q[v])
                        if any(j != i and (q > l).all() and (q < h).all() for j, (l, h, _) in enumerate(parts)):
                            continue
                        out.append([*p, *n, area])
    T = np.array(out)
    T[:, 6] /= T[:, 6].mean()
    return np.ascontiguousarray(T)

def mass_properties(parts, mass):
    """centre of mass and diagonal inertia of the union of (non-overlapping) boxes, uniform density"""
    vol = np.array([np.prod(hi-lo) for lo, hi, _ in parts])
    cen = np.array([(lo+hi)/2 for lo, hi, _ in parts])
    m = mass*vol/vol.sum()
    com = (m[:, None]*cen).sum(0)/mass
    I = np.zeros(3)
    for mi, c, (lo, hi, _) in zip(m, cen, parts):
        d, r = hi-lo, c-com
        for k in range(3):
            i, j = [a for a in range(3) if a != k]
            I[k] += mi*((d[i]**2+d[j]**2)/12 + r[i]**2 + r[j]**2)
    return com, I

_cache = {}
def arm_points(sc):
    key = repr(sorted(sc.P.get('robot', {}).items())) + str(sc.P['phys']['h'])
    if key not in _cache:
        if len(_cache) > 40: _cache.clear()
        _cache[key] = ArmPoints(sc.shapes, sc.P['phys']['h'])
    return _cache[key]

def joint_path(t, Q, dt, lag, T):
    """joint angles on the simulation grid (cubic spline through the recorded frames)"""
    n = int(round((t[T-1]-t[0])/dt))
    ts = np.clip(t[0] + (np.arange(n)+1)*dt - lag, t[0], t[-1])
    q = CubicSpline(t, Q, axis=0, bc_type='clamped')(ts) if len(t) > 2 else np.array([np.interp(ts, t, c) for c in Q.T]).T
    return np.ascontiguousarray(q), n

def simulate(sc, robot, pose0, n_frames=None, forces=False):
    """robot: mapping with t, joints_left, joints_right. pose0: (x, y, yaw) of the flat piece.
    Returns pos (T,3), rot (T,3,3) of the piece at every frame time."""
    global _LIB
    if _LIB is None: _LIB = _load()
    P = sc.P; H = P['phys']; B = P['box']
    t = np.asarray(robot['t'], float)
    T = len(t) if n_frames is None else min(n_frames, len(t))
    dt = H['dt']
    JL, JR = (np.asarray(robot[k], float) for k in ('joints_left', 'joints_right'))
    Q = np.hstack([JL[:, :6], JR[:, :6]])
    q, n = joint_path(t, Q, dt, H['lag'], T)
    travel = np.zeros((len(t), 2))                    # finger travel, left and right
    for a, J in enumerate((JL, JR)):
        if J.shape[1] > 6: travel[:, a] = J[:, 6]
    if n == 0: q = np.ascontiguousarray(Q[:1])
    ap = arm_points(sc)
    base = np.ascontiguousarray([np.r_[sc.base[a][0].ravel(), sc.base[a][1]] for a in ('left', 'right')], float)
    parts = np.ascontiguousarray([np.r_[lo, hi] for lo, hi, _ in sc.parts], float)
    tab = table_points(sc.parts)
    Hh, m = B['H'], H['mass']
    com, I = mass_properties(sc.parts, m)
    com = com + [H['com_x'], H['com_y'], H['com_z']]
    I = I*H['inertia']
    par = np.ascontiguousarray([
        m, *I, *com,
        H['mu_table'], H['mu_tip'], H['mu_knob'], H['mu_robot'],
        H['kr'], H['tau_r'], H['ktab'], H['tau_t'], H['tan_r'], sc.zt,
        H['k_knob'], H['k_body'], H['tan_t'], H.get('pex', 1.0),
        H.get('unload', 100.0), H.get('plough', 0.0)], float)
    x, y, yaw = pose0
    c, s = np.cos(yaw), np.sin(yaw)
    nstat = tab[tab[:, 5] < -0.5, 6].sum()
    z = sc.zt + Hh/2 - m*9.81/(H['ktab']*nstat)
    p0 = np.ascontiguousarray([x, y, z, c, -s, 0, s, c, 0, 0, 0, 1], float)
    out_step = np.ascontiguousarray(np.minimum(np.round((t[:T]-t[0])/dt), n), np.int32)
    pos = np.zeros((T, 3)); rot = np.zeros((T, 3, 3)); frc = np.zeros((T, 3))
    grip = None
    if travel.any() and n:
        ts = np.clip(t[0] + (np.arange(n)+1)*dt - H['lag'], t[0], t[-1])
        grip = np.ascontiguousarray(np.column_stack([np.interp(ts, t, c) for c in travel.T]), float)
    _LIB.set_gripper(None if grip is None else grip.ctypes.data, ap.side.ctypes.data)
    rc = _LIB.simulate(n, dt, q, base, np.ascontiguousarray(AXES, float), np.ascontiguousarray(OFFS, float),
                       len(ap.arm), ap.arm, ap.frame, ap.start, ap.mat, ap.sph, ap.pts, ap.area,
                       len(parts), parts, len(tab), tab, par, p0, T, out_step, pos, rot, frc)
    if rc:                                            # diverged: hold the last finite state
        bad = ~np.isfinite(pos).all(1) | (np.abs(pos).max(1) > 10) | (np.abs(rot).sum((1, 2)) == 0)
        for k in np.nonzero(bad)[0]:
            pos[k], rot[k] = (pos[k-1], rot[k-1]) if k else (p0[:3], p0[3:].reshape(3, 3))
    return (pos, rot, frc) if forces else (pos, rot)
