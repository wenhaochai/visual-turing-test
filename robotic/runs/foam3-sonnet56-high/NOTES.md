# Foam-tipping simulator

`python sim.py IN OUT [--render]`

## How it works
- **Arms** (`geom.py`, `robot.py`): WidowX AI kinematics recovered from the data (reproduces `hand`/`hand_rot` to 1e-15 m). Links carry
  convex shapes that follow the recorded joints; nothing deflects them. Fingers slide by the recorded opening (taken as the travel of
  each finger; under 1 mm is closed). The opening does nothing else, and `hand` poses are not used.
- **Box** (`scene.py`): one rigid body of boxes (slotted plate, raised panel, two notched walls, corner lips).
- **Engine** (`engine.c`, own code, 2 ms steps). Only gravity and contacts move the box: arm surface points inside the foam and box
  points below the table get a spring-damper normal force and stick-slip Coulomb friction. Foam behaviour on arm contacts: force grows
  like depth^0.5; a dent does not fully spring back; a buried fingertip also resists sideways motion in proportion to depth (tip
  friction effectively 1.0 at 2 mm, 1.4 at 16 mm). No attachments, rules or path corrections.
- **Start** (`initpose.py`): x, y, yaw of the flat box fitted to `mask_foam.png`. The box looks nearly the same turned 180 degrees, so
  a yaw outside the usual range is taken only if it fits at least 5% better.
- **Output**: own rasterizer. `plate.jpg` is one still of the empty table made from dev frames. No video is stored.

## What was fitted
- Camera, arm bases, arm shape sizes: finger-tip clicks and robot silhouettes. Box size and table height: corner clicks and silhouettes.
- 38 parameters by CMA-ES on the three dev videos: friction, stiffness, damping, foam terms, mass, inertia, mass centre, timing lag,
  base and table corrections, a few gripper and notch dimensions. Objective: the official mask error plus a box-orientation term
  (orientation tracked from the dev masks), over jittered starts and perturbed physics, so that lucky settings score badly.

## Results on dev
Official score **0.728** (mean error 2.8 / 9.1 / 3.5 px; "nothing moves" 19.9 / 19.1 / 17.7). All three end upright, as in reality.
With 3 mm / 1 degree start errors the mean is about 0.68. With 8% physics errors as well it is about 0.61, and one run in ten falls
below about 0.4. All three videos were used for fitting, so there is **no held-out estimate**; expect less on new videos.

## What is wrong
- **Video 2** is the weakest: the real box slips back after the first lift and is pulled up again. The simulation gets the end right but
  the timing and pose in between are wrong (errors of 20-35 px for parts of it).
- **Sensitive and fragile.** Switching off the fingertip term without refitting drops the score below 0: the parameters depend on each
  other. A new motion can end flat or half-tipped when the real box would stand. The dent term matters little at the nominal setting.
- **Effective values, not measurements**: mass 82 g, table friction 0.10, left base raised 2.6 cm, inertia 0.6 of uniform density.
  Contact forces peak at 10-40 N, surely more than the real ones for so light a box.
- **Changed motions**: with both arms held still the box does not move. With the left arm held still, the right arm alone still tips
  the box in videos 1 and 3 by catching its wall; there is no recording to say whether that is right. Open grippers are untested
  against reality (they stay closed in dev).
- The box does not bend; arm shapes are approximate; cables are only drawn; lighting is simple; frame rails do not collide.
