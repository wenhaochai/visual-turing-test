# Simulator notes

## How it works
- **Start state** (`masks.fit_start`): the box rests on the table; x, y, yaw and which face is up are fitted so
  that its projected outline matches `mask_box.png`.
- **Physics** (`model.simulate`): one MuJoCo run with a free rigid box. Arm links and palm follow `robot.npz` by
  forward kinematics. The 16 finger joints are torque-limited servos aiming at the recorded values (plus small
  offsets), with a response delay, a speed limit and end stops; they stop on contact and grip by friction.
  The hand touches box and table, the arm touches the box. Nothing else acts on the box. If a recording
  starts with a frozen arm pose followed by a jump (dev 1 and 2), those rows take the pose after the jump.
- **Masks** (`masks.py`): the box projected into the camera, minus what the arm and hand hide.
- **Rendering** (`render.py`, own rasteriser): robot at the recorded arm and simulated finger angles; box
  textured from `first.png`, which with box and robot erased is also the background. `novel.mp4` looks from
  56 degrees to the side at a modelled table, curtain and frame.

## What was fitted, to the three dev videos
- Camera (pinhole), table height, box size, hand mount and thumb joint axes from points clicked in the frames;
  arm shapes from its outline.
- 48 physics and hand numbers (`params.json`) by random search (CMA-ES) on the mask score, with priors towards
  physically plausible values and randomised start pose, mount, friction, torque and mass in every trial.
- The finger readings run ahead of the video (fitted delay 0.18 s on top of 0.06 s video lag; the first thumb
  movement shows the same). Modelling this mattered a lot: it made the release in dev 3 come out.

## How good it is
- On dev: score 0.86 (mean error 4.1, 2.9 and 3.3 px).
- **Expect much less on new videos.** Fitting the physics numbers on two dev videos and scoring the third gave
  only 0.45, 0.39 and 0.58 (averaged over slightly perturbed starts). The final numbers use all three, so
  should do somewhat better than that, but the test is still optimistic: camera and model design saw all three.

## What is wrong
- Grasp and release hinge on millimetres. A new motion can miss a grasp that succeeded in reality, or let go
  so that the box flies, lands or rests differently (another face up, several cm off).
- Light touches can be missed: in dev 1 the index finger shifts the real box about 1 cm before the grasp.
- The fitted numbers are not measurements. Independent fits disagree widely on friction, mass and contact
  softness, and several numbers surely make up for errors in geometry.
- Some finger readings (up to 4.6 rad) exceed what a LEAP joint can bend, so they are probably commands. Delay,
  speed limit and end stops are our inference about the real servos.
- The box is rigid: no dented cardboard or moving flaps. Hand and arm are hand-made shapes (no maker's
  meshes, no cables). Fingers pass through each other and the arm. The arm cannot give way.
- Rendering: flat shading, simple shadows, smeared patches where the robot was erased. In `novel.mp4` only
  robot, box and tape are meant to be accurate; the scenery is a stand-in and unseen box faces are plain.
