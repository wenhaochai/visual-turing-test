"""Scene model: calibration, robot kinematics, hand geometry, camera and the MuJoCo simulation.

World frame = base frame of robot.npz (metres, z up).  The only thing that robot.npz drives is
the flange pose (the wrist of the free "palm" body) and the targets of the 16 finger servos.
The box is a free rigid body that only feels gravity and MuJoCo contacts with friction."""
import json
import os

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(os.path.join(HERE, 'calib.json')))
W, H = 640, 480
TABLE_Z = CAL['table_z']
BOX = np.array(CAL['box'])  # full size: long side, short side, height

CAM_R = np.array(CAL['cam']['R'])  # world -> camera (x right, y down, z forward)
CAM_t = np.array(CAL['cam']['t'])
CAM_f = CAL['cam']['f']
CAM_c = np.array(CAL['cam']['c'])
CAM_POS = -CAM_R.T @ CAM_t
MOUNT_R = np.array(CAL['mount']['R'])  # palm frame -> flange frame
MOUNT_t = np.array(CAL['mount']['t'])


def project(X, R=CAM_R, t=CAM_t, f=CAM_f, c=CAM_c):
    Xc = X @ R.T + t
    return f * Xc[:, :2] / Xc[:, 2:] + c, Xc[:, 2]


# ------------------------------------------------------------------ robot data
def load_robot(path):
    d = np.load(path)
    r = {k: np.array(d[k], float) for k in d.files}
    # some recordings start with a stale pose held for a few rows, followed by a jump
    # (the camera already shows the pose after the jump)
    j = r['joints']
    step = np.abs(np.diff(j[:15], axis=0)).max(1) if len(j) > 1 else np.zeros(0)
    big = np.where(step > 0.15)[0]
    if len(big) and np.all(step[:big[0]] < 1e-3):  # only a frozen pose counts as stale
        k = big[0] + 1
        for key in ('joints', 'hand', 'hand_rot'):  # the finger readings are live
            r[key][:k] = r[key][k]
    return r


_ARM_J = [((0, 0, 0.267), (0, 0, 0)), ((0, 0, 0), (-np.pi / 2, 0, 0)), ((0, -0.293, 0), (np.pi / 2, 0, 0)),
          ((0.0525, 0, 0), (np.pi / 2, 0, 0)), ((0.0775, -0.3425, 0), (np.pi / 2, 0, 0)),
          ((0, 0, 0), (np.pi / 2, 0, 0)), ((0.076, 0.097, 0), (-np.pi / 2, 0, 0))]


def arm_fk(q):
    """xArm7 link frames 0..7 in the world (the public model has its base 0.12 m up)."""
    M = np.eye(4)
    M[2, 3] = 0.12
    out = [M.copy()]
    for (xyz, rpy), a in zip(_ARM_J, q):
        T = np.eye(4)
        T[:3, :3] = Rot.from_euler('xyz', rpy).as_matrix()
        T[:3, 3] = xyz
        Rz = np.eye(4)
        c, s = np.cos(a), np.sin(a)
        Rz[:2, :2] = [[c, -s], [s, c]]
        M = M @ T @ Rz
        out.append(M.copy())
    return out


# ------------------------------------------------------------------ LEAP hand
# Every finger is a serial chain: (offset of the joint from the previous joint, hinge axis),
# all frames parallel to the palm frame at zero angle.  Columns of robot.npz are in motor
# order: side, forward, PIP, DIP; the chain order is forward, side, PIP, DIP.
_BASE_Y = [0.0230578, -0.0223922, -0.0678422]
FINGER_CHAINS = [
    [((-0.0071, y, -0.0187), (0, 1, 0)), ((0.0381, -0.0145, 0.0122), (0, 0, 1)),
     ((0.015, 0.0143, -0.013), (0, 1, 0)), ((0.036, 0, 0), (0, 1, 0))] for y in _BASE_Y]
FINGER_COLS = [1, 0, 2, 3]
FINGER_SIGN = np.array([1.0, -1.0, 1.0, 1.0])
THUMB_CHAIN = [(tuple(p), tuple(a)) for p, a in zip(CAL['thumb']['pos'], CAL['thumb']['axis'])]
FINGER_TIP = np.array(CAL['tip'])
THUMB_TIP = np.array(CAL['thumb']['tip'])
CHAINS = FINGER_CHAINS + [THUMB_CHAIN]
NAMES = ['if', 'mf', 'rf', 'th']


def hand_q(fingers):
    """robot.npz finger row(s) (.., 16) -> joint angles in chain order (.., 4, 4)."""
    q = np.asarray(fingers, float).reshape(np.shape(fingers)[:-1] + (4, 4)).copy()
    q[..., :3, :] = q[..., :3, :][..., FINGER_COLS] * FINGER_SIGN
    return q


def _box(c, h):
    return dict(type='box', c=np.array(c, float), h=np.array(h, float))


def _cap(a, b, r):
    return dict(type='capsule', a=np.array(a, float), b=np.array(b, float), r=float(r))


def hand_geoms(tip_r=0.012, tip_len=0.0, width=0.0135):
    """Collision/occlusion shapes. Returns {(chain, link): [shapes]} and palm shapes.
    link k is the body that moves with joint k (k = 0..3)."""
    links = {}
    for i in range(3):
        links[i, 0] = [_box((0.019, -0.007, 0.005), (0.022, 0.011, 0.015))]
        links[i, 1] = [_box((0.007, 0.006, -0.006), (0.014, width, 0.012))]
        links[i, 2] = [_box((0.018, 0.0, -0.001), (0.022, width, 0.013))]
        t = FINGER_TIP + [tip_len, 0, 0]
        links[i, 3] = [_cap((0.002, 0, -0.004), t * [0.5, 1, 0.7], 0.013),
                       _cap(t * [0.5, 1, 0.7], t + [0.006, 0, 0], tip_r)]
    off = [np.array(THUMB_CHAIN[k][0]) for k in range(4)]
    links[3, 0] = [_cap((0, 0, 0), off[1], 0.015)]
    links[3, 1] = [_cap((0, 0, 0), off[2], 0.015)]
    links[3, 2] = [_cap((0, 0, 0), off[3], 0.014)]
    t = THUMB_TIP * (1 + tip_len / 0.045)
    links[3, 3] = [_cap((0, 0, 0), t * 0.55, 0.013), _cap(t * 0.55, t * 1.1, tip_r + 0.0005)]
    palm = [_box((-0.052, -0.022, -0.020), (0.043, 0.058, 0.012)),
            _box((-0.078, 0.008, -0.014), (0.017, 0.022, 0.014))]
    return links, palm


# shapes fixed to the flange (flange frame: z points out of the flange)
def wrist_geoms():
    return [_cap((0, 0, -0.062), (0, 0, -0.030), 0.043)]


def arm_geoms():
    """Collision capsules of the forearm and wrist links 4..7, each in its link frame
    (the sizes are those of the drawn shell, calib.json)."""
    shell = CAL['arm_shell']
    out = {4: [], 5: [], 6: [], 7: []}
    for name, link in (('el', 4), ('el2', 4), ('w5', 5), ('w6', 6), ('w7', 7)):
        a, b, r = shell['cyl'][name]
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        d = (b - a) / L * min(0.6 * r, 0.45 * L)  # rounded ends stay close to the cylinder
        out[link].append(_cap(a + d, b - d, r))
    for name, link in (('fa1', 4), ('fa2', 4), ('w67', 6)):
        pts, rr = shell['tube'][name]
        P = np.array(pts, float)
        u = np.linspace(0, 1, 4)[:, None]
        Q = (1 - u)**3 * P[0] + 3 * (1 - u)**2 * u * P[1] + 3 * (1 - u) * u**2 * P[2] + u**3 * P[3]
        for k in range(3):
            out[link].append(_cap(Q[k], Q[k + 1], float(np.mean(rr))))
    return out


def hand_poses(fingers_row, flange_p, flange_R, hand_off=(0, 0, 0), q=None):
    """World pose (R, p) of every hand link and of the palm for one robot row."""
    Rp = flange_R @ MOUNT_R
    pp = flange_p + flange_R @ (MOUNT_t + np.asarray(hand_off))
    q = hand_q(fingers_row) if q is None else np.reshape(q, (4, 4))
    out = {'palm': (Rp, pp), 'wrist': (flange_R, flange_p)}
    for i, chain in enumerate(CHAINS):
        R, p = Rp, pp
        for k, (off, axis) in enumerate(chain):
            p = p + R @ np.asarray(off)
            R = R @ Rot.from_rotvec(np.asarray(axis, float) * q[i, k]).as_matrix()
            out[i, k] = (R, p)
    return out


# ------------------------------------------------------------------ simulation
DEFAULTS = json.load(open(os.path.join(HERE, 'params.json'))) if os.path.exists(os.path.join(HERE, 'params.json')) else {}
BASE_PARAMS = dict(
    mass=0.12, mu_hand=1.0, mu_table=0.4, torsion=0.01, kp=3.0, kd=0.08, tau=0.6,
    d_mcp=0.1, d_pip=0.05, d_dip=0.1, d_side=0.0, d_th0=0.0, d_th1=0.0, d_th2=0.1, d_th3=0.1,
    tip_r=0.012, tip_len=0.0, width=0.0135, off_x=0.0, off_y=0.0, off_z=0.0, wx=0.0, wy=0.0, wz=0.0,
    lag=1.0, tc_hand=0.008, tc_table=0.006, zeta_table=1.0, impratio=5.0, kp_th=1.0,
    com_x=0.0, com_y=0.0, com_z=0.0, inertia=1.0, mu_roll=0.001, dt=0.002, mu_wrist=0.5, damp=0.03,
    mu_tip=1.0, mu_th=1.0, d_if=0.0, d_mf=0.0, d_rf=0.0,
    dip_s=1.0, q_max=10.0, q_min=-10.0, cmd_tc=0.0, v_max=100.0, zeta_hand=1.0, f_delay=0.0)


def params(override=None):
    P = dict(BASE_PARAMS)
    P.update(DEFAULTS)
    if override:
        P.update(override)
    return P


def _v(a):
    return ' '.join(f'{x:.6g}' for x in np.ravel(a))


def _geom_xml(g, extra, name=''):
    n = f'name="{name}" ' if name else ''
    if g['type'] == 'box':
        return f'<geom {n}type="box" pos="{_v(g["c"])}" size="{_v(g["h"])}" {extra}/>'
    return f'<geom {n}type="capsule" fromto="{_v(g["a"])} {_v(g["b"])}" size="{g["r"]:.5g}" {extra}/>'


def build_mjcf(P, box_size):
    links, palm = hand_geoms(P['tip_r'], P['tip_len'], P['width'])
    def contact(mu):
        return (f'contype="0" conaffinity="3" priority="1" condim="4" '
                f'friction="{mu:.4g} {P["torsion"]:.4g} 0.0001" solref="{max(P["tc_hand"], 2 * P["dt"]):.4g} {P["zeta_hand"]:.4g}"')

    hand = contact(P['mu_hand'])  # palm and links; the fingertips have their own friction
    tips = [contact(P['mu_tip']), contact(P['mu_tip'] * P['mu_th'])]
    xml = []
    act = []
    for i, chain in enumerate(CHAINS):
        s = ''
        for k, (off, axis) in enumerate(chain):
            jn = f'{NAMES[i]}{k}'
            # end stops of the two outer finger joints: the servo still pushes towards its
            # target, but the joint cannot fold beyond them
            stop = f' limited="true" range="{P["q_min"]:.4g} {P["q_max"]:.4g}"' if i < 3 and k >= 2 else ''
            s += (f'<body name="{jn}" pos="{_v(off)}" gravcomp="1">'
                  f'<inertial pos="0.01 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>'
                  f'<joint name="{jn}" type="hinge" axis="{_v(axis)}" damping="{P["damp"]:.4g}" armature="0.003"{stop}/>')
            s += ''.join(_geom_xml(g, tips[i == 3] if k == 3 else hand) for g in links[i, k])
            g = P['kp_th'] if i == 3 else 1.0
            act.append(f'<position joint="{jn}" kp="{g * P["kp"]:.4g}" kv="{P["kd"]:.4g}" '
                       f'forcerange="{-g * P["tau"]:.4g} {g * P["tau"]:.4g}"/>')
        s += '</body>' * 4
        xml.append(s)
    wr = (f'contype="0" conaffinity="1" priority="1" condim="3" friction="{P["mu_wrist"]:.4g} 0.005 0.0001"')
    # wrist shapes are given in the flange frame; express them in the palm body frame
    Ri = MOUNT_R.T
    off = MOUNT_t + np.array([P['off_x'], P['off_y'], P['off_z']])
    wg = ''
    for g in wrist_geoms():
        wg += _geom_xml(_cap(Ri @ (g['a'] - off), Ri @ (g['b'] - off), g['r']), wr)
    arm = arm_geoms()
    for g in arm.pop(7):
        wg += _geom_xml(_cap(Ri @ (g['a'] - off), Ri @ (g['b'] - off), g['r']), wr)
    arm_xml = ''.join(
        f'<body name="arm{l}" gravcomp="1"><freejoint name="arm{l}"/>'
        f'<inertial pos="0 0 0" mass="100" diaginertia="1 1 1"/>'
        f'{"".join(_geom_xml(g, wr) for g in gs)}</body>' for l, gs in arm.items())
    lx, ly, lz = box_size / 2
    m = P['mass']
    # thin-walled cardboard box: inertia between a solid cuboid and a shell
    d = box_size
    I = m / 12 * np.array([d[1]**2 + d[2]**2, d[0]**2 + d[2]**2, d[0]**2 + d[1]**2]) * 1.5 * P['inertia']
    return f'''<mujoco>
<compiler angle="radian"/>
<option timestep="{P['dt']:.4g}" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']:.4g}"/>
<worldbody>
 <geom name="table" type="plane" pos="0 0 {TABLE_Z:.6g}" size="3 3 0.1" contype="2" conaffinity="1"
   friction="{P['mu_table']:.4g} 0.005 {P['mu_roll']:.4g}" solref="{max(P['tc_table'], 2 * P['dt']):.4g} {P['zeta_table']:.4g}" condim="4"/>
 <body name="palm" gravcomp="1">
  <freejoint name="wrist"/>
  <inertial pos="0 0 0" mass="100" diaginertia="1 1 1"/>
  {''.join(_geom_xml(g, hand) for g in palm)}
  {wg}
  {''.join(xml)}
 </body>
 {arm_xml}
 <body name="box">
  <freejoint name="box"/>
  <inertial pos="{P['com_x']:.5g} {P['com_y']:.5g} {P['com_z']:.5g}" mass="{m:.4g}" diaginertia="{_v(I)}"/>
  <geom name="box" type="box" size="{lx:.6g} {ly:.6g} {lz:.6g}" contype="1" conaffinity="0" friction="0.01 0.005 0.0001"
    solref="{max(P['tc_table'], 2 * P['dt']):.4g} {P['zeta_table']:.4g}" condim="3"/>
 </body>
</worldbody>
<actuator>{''.join(act)}</actuator>
</mujoco>'''


def _targets(rob, P):
    """Position targets of the 16 finger motors for every robot row."""
    q = hand_q(rob['fingers'])  # (n, 4, 4)
    q[:, :3, 3] *= P['dip_s']
    d = np.zeros((4, 4))
    d[:3] = [P['d_mcp'], P['d_side'], P['d_pip'], P['d_dip']]
    d[3] = [P['d_th0'], P['d_th1'], P['d_th2'], P['d_th3']]
    d[0, 0] += P['d_if']
    d[1, 0] += P['d_mf']
    d[2, 0] += P['d_rf']
    q = (q + d).reshape(len(q), 16)
    if P['cmd_tc'] > 0 and len(q) > 1:  # response time of the servos (causal low-pass)
        t = rob['t']
        for k in range(1, len(q)):
            q[k] = q[k - 1] + (1 - np.exp(-(t[k] - t[k - 1]) / P['cmd_tc'])) * (q[k] - q[k - 1])
    if len(q) > 1:  # the servos cannot turn faster than v_max (rad/s)
        dq = P['v_max'] * np.diff(rob['t'])
        for k in range(1, len(q)):
            q[k] = q[k - 1] + np.clip(q[k] - q[k - 1], -dq[k - 1], dq[k - 1])
    return q


def start_pose(pose):
    """pose = (x, y, yaw, up) -> box centre, rotation matrix, size in the body frame.
    up says which dimension of the box is vertical (2: the usual one)."""
    x, y, yaw, up = pose
    up = int(up)
    size = BOX[[[1, 2, 0], [0, 2, 1], [0, 1, 2]][up]]
    R = Rot.from_euler('z', yaw).as_matrix()
    return np.array([x, y, TABLE_Z + size[2] / 2]), R, size


def simulate(rob, pose, override=None, record_hand=False):
    """Run the physics from the first robot row to the last.
    Returns the box centre (n, 3) and rotation (n, 3, 3) for every video frame."""
    P = params(override)
    center, R0, size = start_pose(pose)
    m = mujoco.MjModel.from_xml_string(build_mjcf(P, size))
    d = mujoco.MjData(m)
    t = rob['t'] - rob['t'][0]
    n = len(t)
    off = MOUNT_t + np.array([P['off_x'], P['off_y'], P['off_z']])
    # palm body pose per robot row
    Rh = rob['hand_rot']
    pos = rob['hand'] + Rh @ off + [P['wx'], P['wy'], P['wz']]
    Rp = Rh @ MOUNT_R
    rots = Rot.from_matrix(Rp)
    quat = rots.as_quat()[:, [3, 0, 1, 2]]
    for k in range(1, n):
        if quat[k] @ quat[k - 1] < 0:
            quat[k] = -quat[k]
    wv = np.zeros((n, 3))  # angular velocity in the body frame during the step to the next row
    if n > 1:
        wv[:-1] = (rots[:-1].inv() * rots[1:]).as_rotvec() / np.diff(t)[:, None]
    lv = np.zeros((n, 3))
    if n > 1:
        lv[:-1] = np.diff(pos, axis=0) / np.diff(t)[:, None]
    tg = _targets(rob, P)
    fk = np.array([arm_fk(q) for q in rob['joints']])  # (n, 8, 4, 4)
    arm = []
    for l in (4, 5, 6):
        ap = fk[:, l, :3, 3] + [P['wx'], P['wy'], P['wz']]
        ar = Rot.from_matrix(fk[:, l, :3, :3])
        aq = ar.as_quat()[:, [3, 0, 1, 2]]
        for k in range(1, n):
            if aq[k] @ aq[k - 1] < 0:
                aq[k] = -aq[k]
        av, aw = np.zeros((n, 3)), np.zeros((n, 3))
        if n > 1:
            av[:-1] = np.diff(ap, axis=0) / np.diff(t)[:, None]
            aw[:-1] = (ar[:-1].inv() * ar[1:]).as_rotvec() / np.diff(t)[:, None]
        j = m.joint(f'arm{l}')
        arm.append((j.qposadr[0], j.dofadr[0], ap, aq, av, aw))
    wj = m.joint('wrist')
    wq, wd = wj.qposadr[0], wj.dofadr[0]
    bj = m.joint('box')
    bq = bj.qposadr[0]
    fq = [m.joint(f'{nm}{k}').qposadr[0] for nm in NAMES for k in range(4)]
    bid = m.body('box').id
    lag = P['lag'] * 0.1
    sample_t = np.clip(t - lag, 0, t[-1])  # time of the robot data seen in each video frame

    # the robot's motion at every physics step, interpolated between the recorded rows
    dt = m.opt.timestep
    nsteps = int(round(t[-1] / dt))
    now = np.arange(nsteps + 1) * dt
    seg = np.clip(np.searchsorted(t, now, 'right') - 1, 0, max(n - 2, 0))
    nx = np.minimum(seg + 1, n - 1)
    a = np.clip((now - t[seg]) / np.maximum(t[nx] - t[seg], 1e-9), 0.0, 1.0)[:, None]
    kin = [(wq, wd, pos, quat, lv, wv)] + arm  # hand first, then the arm links
    qpos_i = np.concatenate([np.arange(j, j + 7) for j, *_ in kin])
    qvel_i = np.concatenate([np.arange(v, v + 6) for _, v, *_ in kin])
    qpos_t, qvel_t = [], []
    for _, _, ap, aq, av, aw in kin:
        q = aq[seg] * (1 - a) + aq[nx] * a
        qpos_t += [ap[seg] * (1 - a) + ap[nx] * a, q / np.linalg.norm(q, axis=1)[:, None]]
        qvel_t += [av[seg], aw[seg]]
    qpos_t, qvel_t = np.hstack(qpos_t), np.hstack(qvel_t)
    # the finger readings run ahead of the video by more than the arm's: the servos act f_delay later
    ctrl_t = np.stack([np.interp(now - P['f_delay'], t, tg[:, k]) for k in range(16)], axis=1)

    # start state
    d.qpos[qpos_i] = qpos_t[0]
    d.qpos[fq] = tg[0]
    d.qpos[bq:bq + 3] = center
    d.qpos[bq + 3:bq + 7] = Rot.from_matrix(R0).as_quat()[[3, 0, 1, 2]]
    d.ctrl[:] = tg[0]

    out_p = np.zeros((n, 3))
    out_R = np.zeros((n, 3, 3))
    hand_hist = np.zeros((n, 16))
    sample_step = np.searchsorted(now + 1e-9, sample_t)  # first step at or after that time
    nq = 0
    for step in range(nsteps + 1):
        while nq < n and sample_step[nq] <= step:
            mujoco.mj_kinematics(m, d)
            out_p[nq] = d.xpos[bid]
            out_R[nq] = d.xmat[bid].reshape(3, 3)
            hand_hist[nq] = d.qpos[fq]
            nq += 1
        if nq >= n:
            break
        d.qpos[qpos_i] = qpos_t[step]
        d.qvel[qvel_i] = qvel_t[step]
        d.ctrl[:] = ctrl_t[step]
        mujoco.mj_step(m, d)
        if step % 250 == 0 and not (np.isfinite(d.qpos).all() and np.abs(d.qpos[bq:bq + 3]).max() < 10):
            break
    while nq < n:
        out_p[nq] = out_p[nq - 1] if nq else center
        out_R[nq] = out_R[nq - 1] if nq else R0
        nq += 1
    if record_hand:
        return out_p, out_R, size, hand_hist
    return out_p, out_R, size
