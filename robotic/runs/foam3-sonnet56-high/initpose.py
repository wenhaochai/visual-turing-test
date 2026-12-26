"""Fit the flat start pose (x, y, yaw) of the foam piece to the first-frame mask."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

def pose_to_world(sc, pose):
    x, y, yaw = pose
    return np.array([x, y, sc.zt + sc.P['box']['H']/2]), R.from_euler('z', yaw).as_matrix()

def fit_pose0(sc, mask0, q_left, q_right):
    zb = sc.robot_depth(q_left, q_right)
    zb_half = sc.robot_depth(q_left, q_right, 0.5)
    half = mask0[::2, ::2]
    v, u = np.nonzero(mask0)
    # start from the mask centroid, unprojected to mid height
    cam = sc.cam
    d = cam.R.T @ np.array([(u.mean()+0.5-cam.cx)/cam.f, (v.mean()+0.5-cam.cy)/cam.f, 1.0])
    c = cam.C + d*(sc.zt + sc.P['box']['H']/2 - cam.C[2])/d[2]
    def cost_half(p):
        pos, mat = pose_to_world(sc, p)
        return float((sc.box_mask(pos, mat, zb_half, 0.5) ^ half).sum())
    def cost(p):
        pos, mat = pose_to_world(sc, p)
        return float((sc.box_mask(pos, mat, zb) ^ mask0).sum())
    def refine(a):
        p0 = np.array([c[0], c[1], a])
        return minimize(cost_half, p0, method='Nelder-Mead',
                        options={'initial_simplex': p0 + np.array([[0,0,0],[0.02,0,0],[0,0.02,0],[0,0,0.1]]),
                                 'xatol': 5e-4, 'fatol': 1, 'maxiter': 200})
    def polish(p0):
        return minimize(cost, p0, method='Nelder-Mead',
                        options={'initial_simplex': p0 + np.array([[0,0,0],[0.006,0,0],[0,0.006,0],[0,0,0.03]]),
                                 'xatol': 2e-4, 'fatol': 1, 'maxiter': 150})
    def search(yaws):
        start = sorted((cost_half((c[0], c[1], a)), a) for a in yaws)[:3]
        return polish(min((refine(a) for _, a in start), key=lambda r: r.fun).x)
    # The videos show the piece within about 80 degrees of "straight". It looks almost the same turned
    # half a circle (first-frame error only 7-10 % higher), so the rest of the circle is searched too but
    # wins only if it is clearly better.
    usual = search(np.arange(-1.2, 1.45, 0.085))
    other = search(np.arange(1.535, 2*np.pi - 1.285, 0.085))
    best = other if other.fun < 0.95*usual.fun else usual
    x, y, yaw = best.x
    return np.array([x, y, (yaw + np.pi) % (2*np.pi) - np.pi])
