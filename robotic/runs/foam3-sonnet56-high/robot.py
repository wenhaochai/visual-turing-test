"""Approximate geometry of a WidowX AI arm, shapes attached to the kinematic frames 0..6.
Sizes were fitted to the robot silhouettes in the videos. Each entry: (frame, name, vertices)."""
import numpy as np
from geom import box, cyl, EE_X

def finger_side(name):
    """which way a shape slides when the gripper opens: +1, -1, or 0 for shapes that stay put"""
    if not name.startswith(('finger_', 'tip_')):
        return 0
    return 1 if name.endswith('a') else -1

def finger_travel(opening):
    """distance each finger has moved outwards. The recorded value is taken as the travel of one finger
    (the arm maker's convention, 0 to 0.044 m); under 1 mm counts as closed (sensor noise)."""
    return np.clip(np.asarray(opening, float) - 0.001, 0.0, 0.044)

def arm_shapes(p):
    """p: dict of geometry parameters"""
    S = []
    add = lambda f, n, v: S.append((f, n, np.asarray(v, float)))
    g = lambda n, d: p.get(n, d)
    add(0, 'base', box((0,0,0.03), (0.11,0.11,0.06)))
    add(1, 'turret', cyl((0.01,0,0.02), (0,0,1), 0.043*g('s_turret',1), 0.05))
    add(1, 'shoulder', cyl((0.02,0,0.046), (0,1,0), 0.040*g('s_turret',1), 0.10*g('l_shoulder',1)))
    u = g('s_upper', 1)
    add(2, 'upper', box((-0.132,0,0), (0.25,0.042*u,0.042*u)))
    add(2, 'elbow', cyl((-0.264,0,0), (0,1,0), 0.038*g('r_elbow',1), 0.098*g('l_elbow',1)))
    f = g('s_fore', 1)
    add(3, 'riser', box((0.005,0,0.035), (0.055,0.05*f,0.075)))
    add(3, 'fore', box((0.115,0,0.060), (0.19,0.05*f,0.036*g('h_fore',1))))
    add(3, 'fore_end', box((0.205,0,0.060), (0.035,0.088*g('w_end',1),0.040*g('h_fore',1))))
    wm = g('s_wmotor', 1)
    add(3, 'wmotor_a', box((0.240,0.040*g('w_end',1),0.060), (0.055*wm,0.012,0.046*wm)))
    add(3, 'wmotor_b', box((0.240,-0.040*g('w_end',1),0.060), (0.055*wm,0.012,0.046*wm)))
    w = g('s_wrist', 1)
    add(4, 'wrist1', cyl((0.0,0,0), (0,1,0), 0.030*w, 0.066*w))
    add(4, 'wrist2', box((0.045,0,0.0), (0.062,0.058*w,0.052*w)))
    add(5, 'wrist3', cyl((0.0,0,0), (0,0,1), 0.030*g('s_wrist3',1), 0.068*g('s_wrist3',1)))
    bx0, bx1 = g('body_x0', 0.009), g('body_x1', 0.071)
    add(6, 'body', box(((bx0+bx1)/2,0,g('body_z',0.004)), (bx1-bx0, g('body_w',0.085), g('body_h',0.056))))
    add(6, 'carriage', box((0.078,0,0.006), (0.024, g('carriage_w',0.092), g('carriage_h',0.040))))
    kx, ky = g('knob_x', 0.076), g('knob_y', 0.072)
    ks = g('knob_s', 1.0)
    ft = g('finger_t', 1.0)   # finger thickness
    fw = g('finger_w', 1.0)   # finger width
    for s, n in ((1,'a'), (-1,'b')):
        # finger: a tapered prong ending at the recorded point between the tips
        gap = g('tip_gap', 0.003)
        base = [(0.088, s*y, z) for y in (0.006, 0.006+0.034*fw) for z in (-0.013*ft, 0.019*ft)]
        mid = [(0.112, s*y, z) for y in (0.004, 0.004+0.023*fw) for z in (-0.010*ft, 0.013*ft)]
        tip = [(EE_X, s*y, z) for y in (gap-0.0015, gap+0.002) for z in (-0.0035, 0.0035)]
        add(6, 'finger_'+n, base+mid)
        add(6, 'tip_'+n, mid+tip)
        add(6, 'stalk_'+n, box((kx-0.004, s*(ky+0.040)/2, 0), (0.014, ky-0.040, 0.012)))
        add(6, 'knob_'+n, np.vstack([box((kx, s*ky, 0), (0.042*ks,0.022*ks,0.030*ks)), box((kx, s*(ky+0.002), 0), (0.030*ks,0.034*ks,0.038*ks))]))
    return S
