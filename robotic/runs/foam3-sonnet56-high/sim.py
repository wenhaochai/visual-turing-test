"""Simulator of the two-arm foam-tipping scene.

    python sim.py IN OUT [--render]

IN: first.png, mask_foam.png, robot.npz.   OUT: masks.npz (and camera.mp4, novel.mp4 with --render).
"""
import os, sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
sys.dont_write_bytecode = True
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import Scene, load_params
from physics import simulate
from initpose import fit_pose0
from robot import finger_travel

def run(in_dir, out_dir, render=False):
    cv2.setNumThreads(1)
    os.makedirs(out_dir, exist_ok=True)
    z = np.load(os.path.join(in_dir, 'robot.npz'))
    robot = {k: np.asarray(z[k]) for k in z.files}
    # per arm: six joint angles, then how far each finger has opened (it moves the finger bodies, nothing else)
    for arm in ('left', 'right'):
        travel = finger_travel(robot.get('gripper_' + arm, np.zeros(len(robot['t']))))
        robot['joints_' + arm] = np.column_stack([robot['joints_' + arm][:, :6], travel])
    mask0 = cv2.imread(os.path.join(in_dir, 'mask_foam.png'), 0) > 127
    sc = Scene(load_params())
    q0 = (robot['joints_left'][0], robot['joints_right'][0])
    # the only thing taken from the images: where the flat piece lies at the start
    pose0 = fit_pose0(sc, mask0, *q0)
    pos, rot = simulate(sc, robot, pose0)
    masks = np.array([sc.box_mask(pos[k], rot[k], sc.robot_depth(robot['joints_left'][k], robot['joints_right'][k]))
                      for k in range(len(robot['t']))])
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), foam=masks)
    if render:
        from render import render as render_videos
        first = cv2.imread(os.path.join(in_dir, 'first.png'))
        render_videos(sc, out_dir, first, mask0, robot, pos, rot)

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit(__doc__)
    run(args[0], args[1], '--render' in sys.argv[1:])
