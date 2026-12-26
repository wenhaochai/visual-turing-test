# Elastic band simulator

`python sim.py IN OUT [--render]`, one CPU thread: about 5 s without `--render`, 15 s with it.

## How it works
- **Start state** (`initstate.py`): the band mask is thinned to a centre line, hidden gaps are bridged, the loop is
  projected onto the board, and the ribbon's lean is taken from the apparent mask width.
- **Band** (`engine.c`, own C engine): a closed ribbon of 48 sections x 3 lanes of point masses. Damped stretch, shear
  and width springs; bending about both cross-section axes and twist as gradients of an elastic energy (the bending
  moment saturates at sharp folds); self-contact. Symplectic Euler, time step chosen from the stiffness.
- **World** (`physics.py`, `scene.py`): gravity, board, wall, three horizontal pins, and the arm as tapered jaws and
  boxes. Penalty contact with stick/slip Coulomb friction.
- **Robot**: recorded joints and gripper move the robot bodies and nothing else. No grasp flag, attachment or path
  correction; the gripper reading only poses the moving jaw. One run from first to last frame (repeated with half the
  time step only if the state becomes non-finite, which has not happened with these parameters).
- **Output** (`render.py`, `video.py`): masks are the band z-buffered against arm and pins through the calibrated
  camera. Videos draw the same 3-D scene with textures from `IN/first.png`. No video data is stored.

## What was fitted (all on the three dev videos)
- Camera (pinhole with radial distortion); gain and offset per joint, shoulder and elbow sag, video delay (-26 ms).
  The real wrist roll is the recorded value minus 90 degrees.
- Board and pin positions, the arm outline that hides the band, and drawn details (wrist camera, motor, screws).
- About 30 physical parameters (stiffnesses, mass, friction, jaw stiffness and gap, small corrections of pin, board
  and gripper positions) by cross-entropy search of the score on jittered runs, then small robustness adjustments.

## What is wrong with it
- **Dev skill 0.903** (mean error 6-9 px) on the videos everything was fitted to. There is no held-out case, so expect
  less on new ones. Under small shifts of the mask or jitter of the start it usually stays near 0.90.
- **A missed hook is all or nothing:** occasionally the band slips off the jaw or a pin and later frames are wrong.
  One dev case is sensitive to mask width: it drops to 0.72 or 0.61 with the mask dilated by one or two pixels.
- The grip is doubtful: while stretching, the band rides looped round the moving jaw rather than firmly pinched.
- The fitted board is 14 mm higher than first calibrated, so the jaws dip 5-15 mm into it at the grasp (visible in
  `novel.mp4`). Pins are corrected by millimetres, up to 4 % in depth; `camera.mp4` and the masks draw them where the
  pictures show them, `novel.mp4` where the physics has them. These, mass, friction and stiffness are effective values
  that probably absorb calibration errors.
- No frayed edges. Masks draw the band at the fitted 9.6 mm width, so its silhouette is about 30 % too small (wider
  scored worse); videos draw the real 12 mm.
- Errors are largest while the loop swings from the jaws; the arm model can hide a little too much or too little.
- Videos: the arm is simple solids with hardly any cables; surfaces unseen in the first frame are filled in.
