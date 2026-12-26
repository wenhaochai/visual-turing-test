"""Band model, collision geometry and the call into the C engine."""
import ctypes as ct
import os
import subprocess
import tempfile
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
import scene
import initstate

HERE = os.path.dirname(os.path.abspath(__file__))


def load_engine():
    lib = os.path.join(HERE, 'engine.so')
    try:
        L = ct.CDLL(lib)
    except OSError:
        out = os.path.join(tempfile.mkdtemp(), 'engine.so')
        subprocess.check_call(['gcc', '-O3', '-ffast-math', '-fPIC', '-shared', os.path.join(HERE, 'engine.c'), '-o', out, '-lm'])
        L = ct.CDLL(out)
    d, i = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)
    L.simulate.argtypes = [ct.c_int, ct.c_int, d, ct.c_int, i, d, i, d, d, d, ct.c_int, d, d,
                           ct.c_int, ct.c_int, ct.c_double, ct.c_double, d, ct.c_double, ct.c_int, d, d]
    L.simulate.restype = ct.c_int
    L.rasterize.argtypes = [ct.c_int, d, i, d, ct.c_int, ct.c_int, ct.POINTER(ct.c_float), i]
    L.rasterize.restype = None
    return L


ENGINE = None


def engine():
    global ENGINE
    if ENGINE is None:
        ENGINE = load_engine()
    return ENGINE


def _dp(a):
    return a.ctypes.data_as(ct.POINTER(ct.c_double))


def _ip(a):
    return a.ctypes.data_as(ct.POINTER(ct.c_int))


# ------------------------------------------------------------------ parameters
DEFAULT = dict(
    n=48, lanes=3, kwidth=300.0, cross=30.0, cc=0.02, kt=150.0, ct=0.01, kself=150.0, dt=1.25e-4,
    # band: rest size, mass, stretching and shear
    length=0.9883, width=0.009561, thick=0.003284, mass=0.01423, EA=1.267, shear=0.9141,
    # band: bending (flatwise, edgewise), twist, damping, start shape (1 = as in the first frame, 0 = circle)
    bend=2.793e-05, edge=9.7e-05, twist=3.065e-05, cdamp=0.009195, natural=0.9314,
    # contact stiffness and friction
    kc=174.9, jaw_k=1.192, mu_table=0.2188, mu_pin=0.6118, mu_jaw=0.6874, mu_body=0.2539,
    # corrections to the calibrated geometry (m; pin_s: relative shift along the camera ray)
    table_dz=0.01387, pin_dz=-0.006925, pin_du=-0.0006621, pin_dx=0.0005376, pin_r=0.0012, cap_r=-0.0003657,
    pin_s0=0.0005862, pin_s1=0.04306, pin_s2=-0.00575,
    grip_dx=-0.002252, grip_dy=-0.004674, grip_dz=-0.0058, jaw_off=-0.001526, jaw_gap=0.001682,
)


# ------------------------------------------------------------------ collision geometry (gripper frame, closed jaw)
# jaw stations: z, x of the inner face, x of the outer face, half width in y
FIXED_JAW = [(-0.030, -0.0215, -0.0350, 0.0100),
             (-0.050, -0.0180, -0.0310, 0.0090),
             (-0.077, -0.0163, -0.0260, 0.0070),
             (-0.090, -0.0145, -0.0210, 0.0055),
             (-0.100, -0.0122, -0.0155, 0.0040)]
MOVING_JAW = [(-0.030, 0.0050, 0.0240, 0.0100),
              (-0.050, 0.0005, 0.0170, 0.0090),
              (-0.077, -0.0062, 0.0050, 0.0070),
              (-0.090, -0.0095, -0.0030, 0.0055),
              (-0.100, -0.0117, -0.0085, 0.0040)]


def jaw_pieces(stations, inner_shift=0.0):
    out = []
    for (z0, i0, o0, h0), (z1, i1, o1, h1) in zip(stations[:-1], stations[1:]):
        V = []
        for z, xi, xo, hy in ((z0, i0, o0, h0), (z1, i1, o1, h1)):
            for x in (xi + inner_shift, xo + inner_shift):
                V += [[x, -hy, z], [x, hy, z]]
        out.append(np.array(V))
    return out


def moving_jaw(gap):
    """Moving jaw stations with the inner face of the last three set `gap` from the fixed jaw's inner face, so that
    the closed jaws meet flat over the last 23 mm."""
    inner = {z: i for z, i, _, _ in FIXED_JAW}
    return [(z, inner[z] + gap if z <= -0.077 else i, o, h) for z, i, o, h in MOVING_JAW]


def box(x0, x1, y0, y1, z0, z1):
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)


GRIPPER_BOXES = [box(-0.034, 0.022, -0.021, 0.022, -0.030, 0.040),     # jaw carrier and servo
                 box(-0.028, 0.0145, 0.022, 0.063, -0.030, -0.022),    # wrist camera bracket
                 box(-0.034, 0.010, 0.046, 0.082, -0.058, -0.022)]     # wrist camera and back plate
WRIST_BOXES = [box(-0.008, 0.022, -0.085, 0.010, -0.008, 0.052)]
FOREARM_BOXES = [box(-0.145, -0.005, -0.028, 0.022, 0.000, 0.047)]


def hull_planes(V):
    eq = ConvexHull(V).equations
    eq = np.unique(np.round(eq, 7), axis=0)
    return np.c_[eq[:, :3], -eq[:, 3]]


class Colliders:
    def __init__(self):
        self.rows, self.planes = [], []

    def plane(self, p, n, mu):
        self.rows.append([0, -1, 0, 0, mu, *p, *n, 0, 0, 0, 0, 0])

    def cylinder(self, a, u, length, rad, mu):
        self.rows.append([1, -1, 0, 0, mu, *a, *u, length, rad, 0, 0, 0])

    def convex(self, V, body, mu, hard=1.0):
        P = hull_planes(V)
        c = V.mean(0)
        r = np.linalg.norm(V - c, axis=1).max()
        self.rows.append([2, body, sum(len(q) for q in self.planes), len(P), mu, hard, 0, 0, 0, 0, 0, r, 0, *c])
        self.planes.append(P)


def build_colliders(p):
    C = Colliders()
    tz = scene.TABLE_Z + p['table_dz']
    C.plane([0, 0, tz], [0, 0, 1], p['mu_table'])
    C.plane(scene.BOARD_ORG + scene.WALL_V * scene.AX_V, -scene.AX_V, p['mu_table'])
    for base, end in scene.pin_segments(p):
        length = np.linalg.norm(end - base)
        u = (end - base) / length
        stem = length - scene.PIN_CAP_LEN
        C.cylinder(base, u, stem + 0.001, scene.PIN_R + p['pin_r'], p['mu_pin'])
        C.cylinder(base + stem * u, u, scene.PIN_CAP_LEN, scene.PIN_CAP_R + p['cap_r'], p['mu_pin'])
    shift = np.array([p['grip_dx'], p['grip_dy'], p['grip_dz']])
    for V in jaw_pieces(FIXED_JAW, p['jaw_off']):
        C.convex(V + shift, 0, p['mu_jaw'], p['jaw_k'])
    for V in jaw_pieces(moving_jaw(p['jaw_gap']), -p['jaw_off']):
        C.convex(V + shift, 1, p['mu_jaw'], p['jaw_k'])
    for V in GRIPPER_BOXES:
        C.convex(V + shift, 0, p['mu_body'])
    for V in WRIST_BOXES:
        C.convex(V, 2, p['mu_body'])
    for V in FOREARM_BOXES:
        C.convex(V, 3, p['mu_body'])
    return np.array(C.rows, float), np.ascontiguousarray(np.concatenate(C.planes))


# ------------------------------------------------------------------ robot motion
class Motion:
    """Poses of the moving bodies from the recorded joints and gripper: 0 gripper, 1 moving jaw, 2 wrist, 3 forearm,
    4 upper arm, 5 shoulder."""

    def __init__(self, t, joints, gripper, step=0.002):
        t = np.asarray(t, float)
        self.t0, self.step = 0.0, step
        ts = np.arange(0, t[-1] + 0.3, step)
        clip = np.clip(ts, t[0], t[-1])
        if len(t) > 1:
            q = PchipInterpolator(t, joints)(clip)
        else:
            q = np.repeat(joints, len(ts), 0)
        g = np.interp(clip, t, gripper)
        n = len(ts)
        self.traj = np.zeros((n, 6, 12))
        prev = None
        for k in range(n):
            key = (q[k].tobytes(), g[k])
            if prev is not None and key == prev:
                self.traj[k] = self.traj[k - 1]
                continue
            prev = key
            self.traj[k] = body_poses(q[k], g[k])


def body_poses(q, g):
    Ms = scene.fk(scene.correct(q))
    out = np.zeros((6, 12))
    G = Ms[4]
    th = scene.JAW_GAIN * (g - scene.GRIP0)
    c, s = np.cos(th), np.sin(th)
    Rj = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    R1 = G[:3, :3] @ Rj
    p1 = G[:3, 3] + G[:3, :3] @ (scene.JAW_PIVOT - Rj @ scene.JAW_PIVOT)
    for b, (R, p) in enumerate(((G[:3, :3], G[:3, 3]), (R1, p1), (Ms[3][:3, :3], Ms[3][:3, 3]),
                                (Ms[2][:3, :3], Ms[2][:3, 3]), (Ms[1][:3, :3], Ms[1][:3, 3]),
                                (Ms[0][:3, :3], Ms[0][:3, 3]))):
        out[b, :9] = R.ravel()
        out[b, 9:] = p
    return out


# ------------------------------------------------------------------ band
def build_band(start, p):
    P, wdir, length = start
    n, nl, W = p['n'], p['lanes'], p['width']
    off = (np.arange(nl) / (nl - 1) - 0.5) * W
    x0 = (P[:, None, :] + off[None, :, None] * wdir[:, None, :]).reshape(-1, 3).copy()
    x0[:, 2] = np.maximum(x0[:, 2], scene.TABLE_Z + p['table_dz'] + 0.5 * p['thick'])
    L0 = length * p['length']
    h = L0 / n
    w = W / (nl - 1)
    idx = lambda i, j: (i % n) * nl + j
    E, rest, cls = [], [], []
    for i in range(n):
        for j in range(nl):
            E.append((idx(i, j), idx(i + 1, j))); rest.append(h); cls.append(0)
        for j in range(nl - 1):
            E.append((idx(i, j), idx(i, j + 1))); rest.append(w); cls.append(2)
            E.append((idx(i, j), idx(i + 1, j + 1))); rest.append(np.hypot(h, w)); cls.append(1)
            E.append((idx(i, j + 1), idx(i + 1, j))); rest.append(np.hypot(h, w)); cls.append(1)
    E = np.ascontiguousarray(E, np.int32)
    rest = np.array(rest)
    cls = np.array(cls, np.int32)
    kappa0, tau0 = natural_shape(x0.reshape(n, nl, 3), L0, length, p)
    return np.ascontiguousarray(x0), E, rest, cls, kappa0, tau0


def natural_shape(X, L0, length, p):
    """Curvatures and twist of the starting ribbon in its own material frame (same definitions as engine.c).
    natural = 1 keeps them, so the band lies still until something touches it; 0 is a plain circle."""
    n, nl, _ = X.shape
    a, c = np.roll(X, 1, 0), np.roll(X, -1, 0)
    t = (c[:, 0] + c[:, -1]) - (a[:, 0] + a[:, -1])
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    w = X[:, -1] - X[:, 0]
    w = w - t * np.sum(w * t, 1, keepdims=True)
    w /= np.linalg.norm(w, axis=1, keepdims=True) + 1e-12
    nr = np.cross(t, w)
    dd = a - 2 * X + c
    kn = np.sum(dd * nr[:, None], 2)
    kw = np.sum(dd * w[:, None], 2)
    nm = 0.5 * (nr + np.roll(nr, -1, 0))
    tau = np.sum((np.roll(w, -1, 0) - w) * nm, 1)
    nat = p['natural']
    sign = np.sign(kn.sum()) or 1.0
    circle = sign * (L0 / n) ** 2 * 2 * np.pi / L0
    kappa0 = np.stack([nat * kn + (1 - nat) * circle, nat * kw], 2)
    return np.ascontiguousarray(kappa0.ravel()), np.ascontiguousarray(nat * tau)


def time_step(p, h):
    """p['dt'], shortened if the stiffest mode (alternating bending of neighbouring sections) needs it."""
    k = max(p['bend'], p['edge']) / h**3 / p['lanes']
    omega = np.sqrt(16 * k / (p['mass'] / (p['n'] * p['lanes'])))
    return min(p['dt'], 0.9 / omega) * p.get('dt_factor', 1.0)


def simulate(start, motion, times, p):
    """start: initstate.initial_band output. times: video frame times. Returns positions (frames, n, lanes, 3), status."""
    n, nl = p['n'], p['lanes']
    x0, E, rest, cls, kappa0, tau0 = build_band(start, p)
    h = start[2] * p['length'] / n
    par = np.array([time_step(p, h), p['mass'], p['EA'] / h, p['shear'] * p['EA'] / h, p['kwidth'],
                    p['bend'] / h**3, p['cross'], p['cdamp'], p['kc'], p['cc'], p['kt'], p['ct'],
                    p['thick'], 9.81, p['edge'] / h**3, p['kself'], p['twist'] / h], float)
    col, planes = build_colliders(p)
    traj = np.ascontiguousarray(motion.traj)
    out_times = np.ascontiguousarray(np.maximum(np.asarray(times, float) + scene.DELAY, 0.0))
    out = np.zeros((len(times), n * nl, 3))
    status = engine().simulate(n, nl, _dp(x0), len(E), _ip(E), _dp(rest), _ip(cls), _dp(kappa0), _dp(tau0), _dp(par),
                               len(col), _dp(np.ascontiguousarray(col)), _dp(planes),
                               len(traj), traj.shape[1], motion.t0, motion.step, _dp(traj),
                               0.0, len(times), _dp(out_times), _dp(out))
    return out.reshape(len(times), n, nl, 3), status
