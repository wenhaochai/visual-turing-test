"""python sim.py IN OUT [--render]"""
import os
import sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
cv2.setNumThreads(1)
import initstate
import physics
import render


def main():
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit('usage: python sim.py IN OUT [--render]')
    src, out = args
    os.makedirs(out, exist_ok=True)
    rob = np.load(os.path.join(src, 'robot.npz'))
    mask = cv2.imread(os.path.join(src, 'mask_band.png'), cv2.IMREAD_GRAYSCALE)
    t = np.asarray(rob['t'], float)
    t = t - t[0]
    p = dict(physics.DEFAULT)
    motion = physics.Motion(t, rob['joints'], rob['gripper'])
    try:
        start = initstate.initial_band(mask, p['n'], p['width'], p['thick'], p['table_dz'])
    except ValueError as err:                      # no band to be seen in the first mask: nothing to simulate
        print('warning:', err, file=sys.stderr)
        X, band = None, np.zeros((len(t), mask.shape[0], mask.shape[1]), bool)
    else:
        # one run from the first frame to the last; only a numerical blow-up (not the outcome) triggers a finer step
        X, status = physics.simulate(start, motion, t, p)
        if status:
            print('warning: unstable, repeating with half the time step', file=sys.stderr)
            p['dt_factor'] = 0.5
            X, status = physics.simulate(start, motion, t, p)
        band = render.MaskRenderer(motion, t, p).masks(X)
    np.savez_compressed(os.path.join(out, 'masks.npz'), band=band)
    if '--render' in sys.argv:
        import video
        video.render_videos(src, out, motion, t, X, p)


if __name__ == '__main__':
    main()
