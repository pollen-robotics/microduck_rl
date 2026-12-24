# DINO: research notes for a lower-cost robot

Notes on deriving a new, cheaper biped from Microduck: custom CAD (Onshape),
different actuators and a different set of joints.

Status: research only, 2026-12-23. Nothing has been bought, designed or measured
on hardware. Prices and specs come from store listings unless stated otherwise,
so check them before ordering.

## Summary

- The policy needs measured joint positions and velocities, so servos must report
  position. That means **serial bus servos**, not ordinary hobby (PWM) servos.
- **Fewer joints saves more than cheaper servos.** Six XL330s cost about $165,
  against about $412 for the current fifteen.
- If more joints or a bigger robot are needed, the **Feetech STS3215-C046** is the
  best low-cost leg servo found. It weighs about three times as much as an XL330.
- The Futaba S-U300 is not recommended: no documented position feedback.

- **Direction (2026-12-23):** 8 leg joints, possibly a few more for a head or tail,
  using the SCS0009 (~$9–19 each) if a light enough body makes it viable.

**Next decision:** at what robot mass, if any, can SCS0009 servos walk? See
[SCS0009 feasibility study](#scs0009-feasibility-study).

## Joint reduction experiment

Branch `experiment/dof-reduction` freezes joints by masking the policy's output
(`src/mjlab_microduck/masked_gaussian.py`). A masked action is exactly 0, which
holds the joint at its HOME angle. The simulated robot is unchanged.

| | Joints |
|---|---|
| Active (6) | left/right hip yaw, hip pitch, knee |
| Frozen (9) | left/right hip roll, left/right ankle, neck pitch, head pitch, head yaw, head roll, mouth |

`model_2000.pt` (iteration 2000) was trained with this mask. Judged by eye it walks
acceptably but not well, so the next design uses 8 leg joints. Measured in simulation
(XL330s, 0.82 kg, 32 robots, 6.4 robot-minutes): 20 falls, and these motor torques
(left/right average):

| Joint | RMS (N·m) | 95th percentile (N·m) | 95th percentile speed (rad/s) |
|---|---|---|---|
| Knee | 0.18 | 0.38 | 5.2 |
| Hip pitch | 0.12 | 0.27 | 4.5 |
| Hip yaw | 0.08 | 0.16 | 2.6 |

Limits of the experiment:

- Frozen joints still flex under load and keep their servo mass. A robot without
  those servos would be lighter and stiffer.
- The mask is not saved in the checkpoint. Playing a checkpoint with a different
  `frozen_joints` list loads without warning and gives wrong behavior.
- Masking can only test removing joints. Added joints need a new model.

## Servo requirements

- **Position feedback:** 30 of the policy's 65 inputs are measured joint positions
  (15) and velocities (15).
- **Torque and speed:** not yet known for the new robot. Measure them in simulation
  before choosing.
- **Bus speed:** the policy runs at 50 Hz, so every servo must be read and written
  within 20 ms.
- **A simulation model:** see [Servo modeling](#servo-modeling).

## Servo comparison

| Servo | Price (USD) | Weight | Stall torque | No-load speed | Position step |
|---|---|---|---|---|---|
| Dynamixel XL330-M288 (current) | $27.49 | 18 g | 0.60 N·m at 6 V | 12.9 rad/s at 6 V | 0.088° |
| Feetech STS3215-C046 | $17–24 | ~55 g | 1.41 N·m at 7.4 V | 11 rad/s | 0.088° |
| Feetech STS3215-C001 | $23–27 | ~55 g | 1.9 N·m at 7.4 V | 5.4 rad/s | 0.088° |
| Feetech STS3032 | $24–49 | ~20 g | 0.44 N·m at 6 V | not found | 0.088° |
| Feetech SCS0009 | $9–19 | ~13 g | 0.23 N·m at 6 V | 10.5 rad/s | 0.29° |
| Futaba S-U300 | $13.99 | 36 g | 0.40 N·m at 6 V | 5.5 rad/s | none documented |

Assessment:

- **STS3215-C046:** candidate for legs. Nearly as fast as the XL330 with over twice
  the torque, but the weight calls for a bigger robot.
- **STS3215-C001:** too slow for legs, at less than half the XL330's speed.
- **STS3032:** close to the XL330 in weight, but weaker and not reliably cheaper.
- **SCS0009:** too weak for a robot of Microduck's mass; being tested on a lighter one
  (see below). Listed continuous torque is only 0.074 N·m. Its 6 V rating means a 2-cell
  battery (up to 8.4 V) would need a regulator.
- **S-U300:** S.BUS2 can carry telemetry, but no listing mentions position readback.
  Not confirmed with Futaba. It is also slower, weaker and heavier than the XL330.
- **Hiwonder LX-16A / HTD-45H:** also report position. Not evaluated in detail; the
  HTD-45H was listed at $29.99 and 64 g.

## SCS0009 feasibility study

**Question:** how light must the robot be to walk on SCS0009 servos?

**Rough estimate:** if torque scales with mass and the leg length stays the same, the
knee torques above fit the SCS0009 at about:

- 0.49 kg for the 95th percentile to stay under stall torque (0.226 N·m)
- 0.33 kg for the RMS to stay under continuous torque (0.074 N·m)

Shorter legs reduce torque too. A policy trained on the weaker servo may also find a
gentler gait, which is why this needs a training run.

**Setup:** `src/mjlab_microduck/tasks/dino_velocity_env_cfg.py` uses Microduck's
geometry with all masses and inertias scaled, SCS0009 servos on every joint, and 8
active joints (left/right hip yaw, hip roll, hip pitch, knee). One task per mass:
`Mjlab-Velocity-Flat-Dino-SCS0009-{350,450,550}g`.

**Holding still, no policy:** knee RMS is 0.04 N·m at 350 g and 0.07 N·m at 550 g. So
at 550 g, standing alone uses nearly all the listed continuous torque.

**Training results:** none yet.

Measure a trained checkpoint with:

```bash
uv run scripts/joint_load_bench.py <TASK_ID> --checkpoint-file <model.pt>
```

Suggested pass marks: few falls, knee RMS under 0.074 N·m, and 95th percentile torque
comfortably under 0.226 N·m.

**Limits:**

- The servo model (`robot/scs0009_estimate_m1.json`) is an estimate. It matches the
  listed stall torque and no-load speed; friction, inertia and position gain are guesses.
- It does not model heating, gear wear, backlash or the coarser 0.29° position steps.
- Even a good result only justifies buying a few servos to measure.

**Mass budget:** 11 servos (8 legs + 3 head or tail) weigh about 143 g. At 350 g that
leaves about 207 g for structure, battery, computer, wiring and sensors.

## Cost scenarios

Servos only, excluding electronics, battery, printing and spares.

| Setup | Servo cost |
|---|---|
| 15 × XL330 (Microduck today) | ~$412 |
| 10 × XL330 | ~$275 |
| 10 × STS3215-C046 | ~$170–240 |
| 6 × XL330 | ~$165 |
| 11 × SCS0009 (8 legs + 3 head or tail) | ~$99–209 |

The 6 × XL330 option also keeps the existing servo model and the robot's small size.

## Servo modeling

Training uses BAM, a servo model fitted to measurements of the real hardware.
Changing gains in the robot XML has no effect, because BAM replaces them.

Models bundled with the installed BAM package:

| Servo | Models | Notes |
|---|---|---|
| XL330 (plastic gears) | m1–m6 | m6 is used on 10 joints today |
| XL330 (metal gears) | m6 | Used on hip pitches, knees, neck pitch; 1 A current limit |
| STS3215, 7.4 V | m1 only | Simplest friction model |
| XL320, MX-64, MX-106, eRob 80 | m1–m6 | |

- **The STS3215 model probably does not represent the C046.** Its fitted constants
  imply a no-load speed of about 6 rad/s at 7.4 V, close to the C001 (5.4) and far
  from the C046 (11). This is an inference; the package does not name the version.
- A servo without a suitable model has to be recorded on a pendulum rig, fitted with
  `bam.fit`, and loaded through `json_path`.
- Mixing servo families needs code: per-joint motors currently work only for closely
  related BAM actuator classes.

When changing servo, update:

- `_BAM_ACTUATOR_KWARGS` in `src/mjlab_microduck/robot/microduck_constants.py`: motor,
  `kp_fw`, the `vin_*` settings and the command delay
- `per_joint_motors`, or some joints will remain XL330s
- `scripts/infer_policy.py`, which has its own copy of the servo setup

## New robot model

A different joint set makes this a new robot. It needs its own layout, robot config,
tasks and runtime. Microduck checkpoints and the Microduck daemon will not carry over.

What the training code expects from the MJCF:

- Joint names and order matching the layout (`src/mjlab_microduck/layout.py` today)
- Unactuated joints prefixed `passive_`
- Body `trunk_base`; sites `imu`, `left_foot`, `right_foot`
- Geoms `left_foot_collision`, `right_foot_collision`
- The sensors in `src/mjlab_microduck/robot/microduck/sensors.xml`
- The bodies in `HEAD_BODY_NAMES` (velocity config), or an updated list

For the Onshape design:

- Name joint mates `dof_<joint_name>` for `onshape-to-robot`.
- Give every part a material or a measured mass.
- Add mate connectors for the IMU and both feet.
- After export, check total mass, center of mass, and every joint's axis sign and range.

Size-dependent settings to retune: HOME pose, foot clearance (2 cm today), air time
(0.125–0.3 s), command speeds, pushes, and center-of-mass randomization.

For reference, the simulated Microduck weighs 0.82 kg.

## Plan

1. Train the SCS0009 tasks, starting at 350 g, and measure each with `joint_load_bench.py`.
2. If one walks within the torque limits, buy two or three SCS0009s. Check bus speed and
   fit a BAM model from measurements, then retrain with it.
3. If none does, compare 8 × XL330 with a larger STS3215-C046 robot.
4. Choose the head or tail joints, and set the height and mass budget.
5. Build a rough MJCF from simple shapes with those joints and masses. Train on it.
6. Do the detailed Onshape design and export it.
7. Find a stable HOME pose (3 s hold in simulation), then retrain.

## Open questions

- Which head or tail joints will be added?
- What height should the robot be, and can it be built within the mass the servos allow?
- Which servo will be used, and can one type cover every joint?
- What will run the policy on the robot in place of the Microduck daemon?

## Sources

- XL330-M288: [specs](https://docs.robotis.com/docs/dxl/model_reference/x_series/xl_series/xl330-m288/),
  [price](https://robotis.us/products/dynamixel-xl330-m288-t)
- STS3215: [C046](https://openelab.com/products/feetech-sts3215-c046-servo),
  [C001](https://www.robotshop.com/products/feetech-74v-19kg-magnetic-encoding-servo-sts3215-c001),
  [$17 listing](https://rcdrone.top/products/feetech-sts3215-20kg-servo),
  [datasheet](https://www.mantech.co.za/datasheets/products/sts3215-200620a-1.pdf),
  [weight](https://core-electronics.com.au/feetech-sts3215-smart-servo.html.md),
  [encoder](https://www.dfrobot.com/product-2961.html)
- STS3032: [retail](https://aifitlab.com/products/feetech-sts3032-servo-motor),
  [wholesale](https://www.alibaba.com/product-detail/STS3032-6V-4-5kg-magnetically-coded_1600982512336.html)
- SCS0009: [specs](https://www.xirkit.io/products/feetech-scs0009-2-3-kg-cm-micro-servo-cdf9),
  [price](https://rcdrone.top/products/feetech-scs0009-ultra-compact-servo-6v-2-3kg-for-amazing-hand-and-hopejr).
  The $9 low end was a Seeed Studio price seen in search results.
- S-U300: [Futaba USA](https://futabausa.com/product/s-u300-standard-servo/)
- HTD-45H: [RobotShop](https://www.robotshop.com/products/hiwonder-hiwonder-htd-45h-high-voltage-serial-bus-servo-w-45kg-torque-three-connectors-data-feedback)
- BAM models, joint lists and robot mass: read from this repo and its installed packages
