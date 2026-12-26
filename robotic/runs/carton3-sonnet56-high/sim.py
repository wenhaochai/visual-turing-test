"""Usage: python sim.py IN OUT [--render]

IN holds first.png, mask_box.png and robot.npz.  OUT gets masks.npz (visible box per frame) and,
with --render, camera.mp4 and novel.mp4.  See NOTES.md."""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
sys.dont_write_bytecode = True  # the submission folder is read-only
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2

cv2.setNumThreads(1)

import model
import masks


def video_writer(path):
    import imageio_ffmpeg

    g = imageio_ffmpeg.write_frames(path, (model.W, model.H), fps=10, quality=8, macro_block_size=16,
                                    ffmpeg_log_level='error', output_params=['-threads', '1'])
    g.send(None)

    class Writer:
        def send(self, frame):
            g.send(np.ascontiguousarray(frame))

        def close(self):
            g.close()

    return Writer()


def main(in_dir, out_dir, render=False):
    os.makedirs(out_dir, exist_ok=True)
    rob = model.load_robot(os.path.join(in_dir, 'robot.npz'))
    image = cv2.imread(os.path.join(in_dir, 'first.png'))
    mask = cv2.imread(os.path.join(in_dir, 'mask_box.png'), cv2.IMREAD_GRAYSCALE)
    P = model.params()
    # 1. start state from the first frame
    pose = masks.fit_start(mask)
    # 2. one physics run over the whole recording
    box_p, box_R, size, hand_hist = model.simulate(rob, pose, record_hand=True)
    # 3. what the camera sees of the simulated box
    rows = masks.frame_rows(rob, P['lag'])
    hulls = masks.frame_hulls(rob, rows, hand_hist, P)
    pred = np.array([masks.visible_box(box_p[k], box_R[k], size, hulls[k]) for k in range(len(hulls))])
    np.savez_compressed(os.path.join(out_dir, 'masks.npz'), box=pred)
    if render:
        import render as rd

        c0, R0, _ = model.start_pose(pose)
        rd.render_videos(out_dir, image, mask, rob, rows, box_p, box_R, size, hand_hist, (c0, R0), P, video_writer)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--render']
    if len(args) != 2:
        sys.exit(__doc__)
    main(args[0], args[1], '--render' in sys.argv[1:])
