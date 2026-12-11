> **Note (2026-12-11):** this document describes the October 2026 state of the footsteps work, on the OLD robot
> model and the OLD 61 → 14 observation layout (branch `footsteps`). The task was since ported to the final CAD
> model and the 65 → 15 "mouth-v1" layout: the constants re-measured on the current model are in
> `src/mjlab_microduck/footsteps.py` and `src/mjlab_microduck/tasks/microduck_footsteps_env_cfg.py`.

# Footsteps: FootstepNet planning + a footstep-tracking policy for Microduck

Synthesis of the October 2026 work replicating Rhoban's Sigmaban setup on Microduck: a robot that puts its feet
on footsteps planned by FootstepNet. It covers the measurements that chose the design, the footstep-tracking
policy, the retrained planner, the robot runtime, and what the robot tests showed.

**Status (end of October 2026)**

- It works on a real robot (alpha and beta).
- You can drive it with the gamepad, with steps proportional to the stick.
- It walks printed 1:1 footstep patterns.
- `robotctl robot goto X Y THETA` walks to a pose.
- `robotctl robot goto tag ID` finds a printed AprilTag and stands on its footprints. On the beta it lands a few
  centimetres off, because of a camera-yaw offset that is not fixed yet (see §8.4).

References:

- Planner: [rhoban/footstepnet_envs](https://github.com/rhoban/footstepnet_envs).
- Sigmaban policies: [Rhoban/Sigmaban_playground](https://github.com/Rhoban/Sigmaban_playground).

---

## 1. Architecture

```
            goal (pose / stick / tag)                    every touchdown
                       │                                       │
   ┌───────────────────▼───────────────────┐        ┌──────────▼───────────┐
   │ FootstepNet planner (ONNX, 8 → 3)      │        │ contact odometry      │
   │ next step relative to the neutral pose │◄───────│ support foot = anchor │
   └───────────────────┬───────────────────┘        │ foot; sole poses (FK) │
                       │ swing-foot target           └──────────▲───────────┘
   ┌───────────────────▼───────────────────┐                   │
   │ footstep-tracking policy (61 → 14)     │───── joints ──────┘
   │ twist slot = target (dx, dy, dyaw)     │
   │ in the current support sole frame      │
   └────────────────────────────────────────┘
```

- The swing foot's target is fixed when the swing starts, and the next one is computed at every touchdown.
- A touchdown means the contact odometry moves its anchor to the other foot. That rule is identical in training
  and on the robot.

---

## 2. Measure first: why a footstep-conditioned policy

Sigmaban kept a clocked velocity policy and added a linear least-squares map from footsteps to velocity commands
(`footsteps_mapper`). Before choosing, we measured whether the deployed velstand (Hub v8, backlash, flat) could be
driven like that. The tools are `scripts/footsteps_sample.py`, `footsteps_analyze.py` and `footsteps_reach.py`.

| measurement | result |
|---|---|
| cadence | fixed at 0.26 s per step (cv 0.06), independent of speed |
| map error with a constant command | dx 7.5 mm, dy 3.8 mm, dθ 3.4° RMS (floor within one env: 3.7 mm, 2.2 mm, 0.9°) |
| map error with a new command every step (how a planner drives) | dx 23.6 mm naive, 12.8–14.5 mm with a this-plus-previous-command model |
| memory | about 50 % of each step is set by the *previous* command; the left/right split of a turn is history-dependent |
| speed tracking | velstand reaches only ~0.43× the commanded vx and stands still at vx 0.1 and −0.2 |
| kinematic reach (level trunk) | dx −116…+119 mm, dy −11…+23 mm, dθ −52…+44° |

**Decision:** train a policy that sees the footstep target itself. A mapper on top of velstand gives 1–2.5 cm
errors that can't be removed, because of the momentum lag and history-dependent attractors.

Measurement gotchas:

- Average the foot axis per env in the site frame. Averaging over envs with random yaw flips it 180°.
- A touchdown must accept a support foot that is down now *or* was down one tick ago. Requiring both feet to be
  down at once dropped half the steps and faked a 0.52 s cadence.

---

## 3. The contract (`src/mjlab_microduck/footsteps.py`)

One module shared by the env, FootstepNet and the runtime:

- **Pose:** planar `(x, y, yaw)` of the **sole centre**, which is 7 mm ahead of the `*_foot` site (x forward).
  Sole: 54 × 41 mm.
- **Neutral landing:** the feet parallel, `FEET_SPACING = 0.095 m` apart (the walking stance). There is no
  toe-out; the user chose "parallel neutral".
- **Planner action:** a step relative to the neutral pose, written as if the support foot were the right one.
  A left support mirrors dy and dθ. `to_support_frame` and `to_neutral_frame` convert between the conventions.
- **Support foot:** whichever foot holds the lowest point of the `alpha16` sole anchor set for 2 ticks. This is
  the runtime odometry rule (`odometry/src/lib.rs`).
- **Planner limits:** deliberately left unset in the module (they raise until measured on the trained policy).
  Provisional limits are passed on the command line.

---

## 4. The footstep-tracking policy

### 4.1 Task: `Mjlab-Footsteps-Flat-Backlash-MicroDuck`

`src/mjlab_microduck/tasks/microduck_footsteps_env_cfg.py` is the velocity recipe (robot, domain randomization,
observation noise and delays, gait regularizers) with the twist command replaced:

- **Command (`FootstepCommand`, in mdp.py):** the swing foot's target `(dx, dy, dyaw)` in the support sole frame,
  carried in the 61D observation's twist slot. The support switches on the odometry rule.
  - Target sampling mixes: 40 % "repeat the previous step plus noise" (steady walking), 10 % the exact neutral
    step (stepping in place), and the rest uniform.
  - The range ramps from velstand's envelope `((-0.05, 0.035), (-0.012, 0.015), (±0.17 rad))` to
    `((±0.06), (-0.015, 0.030), (±0.52 rad))` between iterations 500 and 3000.
  - dx was ±0.10 in the first design and was narrowed to ±0.06 to match the 5 cm planner.
- **Rewards:** the velocity-tracking pair is removed and two terms are added:
  - `footstep_placement` (+1): paid once per *real* step, `exp(-25·|Δxy| - 5·|Δyaw|)` (Sigmaban's form), scaled by
    `min(step duration / 0.25 s, 1)`. It returns value/dt, so the weight equals the reward per step.
  - `footstep_swing_progress` (+2): potential-based approach of the swing foot to its target. It integrates to
    start distance minus end distance, so it can't be farmed.
- **Gait terms:** air time, clearance, swing height, slip and pose are kept. They gate on ‖command‖ > 0.01, which
  is always true, so this policy always steps. Standing still stays velstand's job, with hot-swaps at runtime.
- **Warm start:** `MICRODUCK_WARM_START=1 --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750`
  (the walk policy `alpha_walking.onnx` came from). The velocity curricula are collapsed to their final stage.

### 4.2 Run 1: reward farming

At iteration 145 the run showed **13 support switches/s** (real steps are about 4/s). Rocking flipped the lowest
sole point between two grounded feet, and every flip paid.

Fix (`c4fb239`):

- A switch only pays if the landing foot was off the ground (contact sensor) for ≥ 60 ms and the step lasted
  ≥ 125 ms.
- Pay scales down for steps shorter than 0.25 s, so a faster cadence earns nothing extra.
- A geometric "10 mm lift" gate was tried first; under domain randomization it rejected 81 % of real walker steps.
- A new metric, `switches_per_s`, is logged next to `steps_per_s` so farming shows up immediately.

### 4.3 Run 2: `m09310ur` (COACH, 6000 iterations, ~1.5 s/iteration)

| iteration | target range | placement error | steps/s vs switches/s |
|---|---|---|---|
| 1000 | 21 % | 14 mm / 1.8° | 4.21 / 4.22 |
| 3000 | 100 % | 15 mm / 2.0° | 4.04 / 4.04 |
| 5999 | 100 % | 13.5 mm / 1.9° | 4.06 / 4.08 |

- Episodes reach about 97 % of maximum length.
- Every penalty stays ≤ 0.

**Headless `infer_policy` (CPU MuJoCo + BAM, backlash scene, `--delay 1`)**, walking FootstepNet plans to a goal:

| checkpoint | mean miss | p90 |
|---|---|---|
| 2250 | 5.5 mm / 1.2° | 6 mm |
| 3750 | 5.5 mm / 1.6° | 6 mm |
| 5999 | 6.7–6.9 mm / 1.2–1.4° | 8 mm |

- No falls over 24 s.
- **3750 is the one deployed** (tested first on the robot, and no worse in simulation).

Gotcha: a headless harness around `PolicyInference` must pass `use_projected_gravity=True`. The class defaults to
the raw accelerometer, while `main()` passes True. Without it every policy, including the deployed walker, falls
within 1–3 s. This was first misdiagnosed as an `infer_policy` backlash problem.

### 4.4 Viewer

```
uv run scripts/infer_policy.py --new-cmd-obs --delay 1 \
  --scene src/mjlab_microduck/robot/microduck/scene_walk_backlash.xml \
  --walking policies/footsteps_m09310ur_3750.onnx \
  --footsteps footstepnet.onnx [--goal X Y YAW_DEG] [--goal-foot left|right] [--obstacle X Y R]
```

`footstepnet.onnx` is the planner from the Hub (`hf download apirrone/microduck-footsteps footstepnet.onnx`), or a fresh
export from the fork.

- The next target is drawn as a white sole with a red toe edge.
- The rest of the plan fades out (left foot cyan, right orange).
- The goal is green, landed footprints are grey, and the obstacle is a red disc.
- `N` gives a new random goal.

---

## 5. FootstepNet, retrained for Microduck

### 5.1 Setup: the fork [`pollen-robotics/footstepnet_envs`](https://github.com/pollen-robotics/footstepnet_envs), branch `microduck`

FootstepNet's home is now a fork of Rhoban's repo. Its full guide is `microduck/README.md` there.

- **One generic commit** (could go back to Rhoban): an `area` option for the start/goal sampling square (default
  2 m, as before), and the obstacle and ball envs keep a caller's `obstacle_position`.
- **Microduck env:** `gym_footsteps_planning/envs/microduck.py` defines the geometry, the limits and the env
  `microduck-footsteps-any-obstacle-multigoal-v0`:
  - start and goal within ±1 m (Sigmaban: ±2 m);
  - obstacle 15 cm ahead of the goal, radius ≤ 12 cm;
  - tolerance 2 cm / 5°;
  - 50-step cap.

  Training goes through upstream's own `train_sbx.py`, with an entry in `hyperparams/crossq.yml`.
- **Hyperparameters are upstream's** (as asked): CrossQ, lr 1e-3, buffer 1e6, batch 256, 16 envs, 512 gradient
  steps every 4 env steps, net [384, 256].
- **Dependencies:** jax 0.6.2 and flax < 0.11 (newer jax breaks tensorflow_probability, which sbx uses), plus
  onnxruntime.
- **Speed:** it trains on a GPU (COACH: ~550–2250 steps/s). The laptop manages ~410 on GPU and 44 on CPU. Most of the
  cost is the 512 gradient updates every 4 env steps.
- **Superseded:** the planner first lived in a `footstepnet/` folder in this repo, a wrapper around the
  unmodified upstream. The fork replaces it and the folder is removed. The run-2 model re-exports from the fork
  bit-identically.

### 5.2 Runs

| run | limits (dx fwd/bwd, dy, dθ) | stopped at | success (300 episodes) | steps to goal |
|---|---|---|---|---|
| 1 | 10/10 cm, 2 cm, 30° | 4.7 M (plateau at ~0.5 M) | 100 % | 13.5 |
| 2 | **5/5 cm**, 2 cm, 30° | 1.03 M (plateau at ~0.5 M) | 99–100 % | 22 |

The user found 10 cm steps too long, so run 2 is the one in use. Both plateau early; the full 15 M steps aren't
needed.

### 5.3 Export and checks

- **`microduck/export_onnx.py` (fork):** the eval-mode actor (BatchRenorm folded into the dense layers) becomes
  `obs [N,8] → step [N,3]`. The limits and foot geometry go into the metadata key `options`.
- **Check against the original model:** the ONNX matches `model.predict` to 4e-6. Run jax on the CPU for this
  check: GPU jax does float32 matrix multiplies in TF32, which differ by ~4e-3.
- **Python planner** (`microduck/planner.py` in the fork, same as `src/mjlab_microduck/footstep_planner.py` here;
  numpy + onnxruntime): reproduces the gym env rollouts exactly (50/50 episodes, 3e-6).
- **Rust planner** (`duck-footstep-control`): matches the Python reference over 221 planned steps (1e-6), both
  with a stub network and with the real ONNX file.

---

## 6. Robot runtime (`pollen-robotics/microduck`, branch `footsteps`)

| piece | where |
|---|---|
| sole poses from odometry (`Odometry::sole_poses`) | `odometry/` |
| planner loop, follower, stick mapping, pattern and goal runners (pure logic) | `duck-footstep-control/` (new crate) |
| `footsteps` net slot + planner on `ort` (`load_planner`) | `duck-control/` |
| controller modes, config, `robot.footsteps` / `robot.footstepGoal` (API v46) | `robotd/`, `duck-ipc-proto/` |
| `robot footsteps <pattern.json>`, `robot goto X Y THETA [--foot]`, `robot goto tag ID [--look-only]` | `robotctl/` (`src/tag.rs`) |
| design notes | `docs/design/robotd-design.md` §4.4.1 |

### 6.1 Turning it on

```
sudo robotctl configure  →  [policy] footstep_control = on
```

- This fetches `footsteps.onnx` and `footstepnet.onnx` from the public Hub repo
  [`apirrone/microduck-footsteps`](https://huggingface.co/apirrone/microduck-footsteps). A private copy is at
  `pollen-robotics/microduck-footsteps`; the robot can't fetch a private repo without a token. The files land in
  `/var/lib/robot/policies/…`, and the reload picks them up with no restart.
- If it's on but the files aren't there, the robot walks normally and says why in the log.
- `footsteps` and `footstep_planner` remain as file overrides.
- The Hub repo also holds `patterns/` (A4 PDF + JSON) and `tags/` (A4 tag sheets).

### 6.2 Modes

- **Stick:** the step is proportional to the stick. Each axis's fraction of full deflection is multiplied by
  that axis's limit (5 cm, 2 cm, 30°) and clipped the way FootstepNet clips. The pad's default full-stick
  values (0.4 m/s, 0.3 m/s, 1.0 rad/s) set the scale.
  - The first version planned with FootstepNet toward a goal pushed 1 s ahead. Every deflection came out as a
    full step, because FootstepNet reaches a goal in the fewest steps, and below one step it only aims within its
    2 cm / 5° tolerance.
  - A released stick means the neutral step (stepping in place). After 0.4 s idle the robot hands back to
    velstand at the next touchdown.
- **Patterns:** `robotctl robot footsteps x.json` (sheets from `scripts/footsteps_patterns.py`). The pattern is
  anchored at the current stance, walks the marks, and hands back on the touchdown of the last mark. Each miss is
  logged ("footstep mark").
- **Goal:** `robotctl robot goto X Y THETA [--foot left|right]` in the robot's frame (the stance midpoint).
  FootstepNet replans at every touchdown, the other foot squares up at the end, and the final miss is logged.
  Goals beyond 1.5 m in the robot frame are refused, and a goal is abandoned after 70 touchdowns.
- **Tag:** `robotctl robot goto tag ID` (§8.4). Every mode is cancelled by the stick and outranked by body-pose
  mode and skills.

---

## 7. Printed sheets

- **Patterns** (`scripts/footsteps_patterns.py` in this repo): six FootstepNet plans drawn 1:1 on A4:
  `forward_15cm`, `backward_10cm`, `turn_left_90`, `turn_right_90`, `arc_left_45`, `side_left_6cm`.
  - The dashed START soles are printed at the **standing** spacing of 84 mm. FK of the home pose gives 83.6 mm,
    and velstand standing gives 85.6 mm. They were first printed at the 95 mm walking spacing, about 5 mm outside
    each foot.
  - Each sole has a cross at its centre and a red toe edge.
  - A 100 mm bar on each page checks the print scale.
- **Tags** (`scripts/footstep_tag_sheet.py` in the runtime repo): a tag36h11 tag with a 100 mm black square.
  Its footprints are 130 mm in front, 84 mm apart, toes toward the tag.

---

## 8. What the robot tests showed

### 8.1 Stick and patterns (alpha)

- Footstep tracking works on the real robot.
- Patterns originally ended with 3 needless steps in place, which is now fixed.
- The stick felt on/off; that is now fixed with the proportional mapping.

### 8.2 Beta camera calibration (PR #484, branch `beta-camera-intrinsics`)

The beta's GC2093 had no intrinsics. It was solved on unit *sky-gtc* from a `duckslam record` session with a
printed 11×8 ChArUco (`DICT_4X4_1000`, legacy pattern, 20.75/15.58 mm):

| | value |
|---|---|
| fx, fy | 695.6, 696.0 px (1280×720) |
| cx, cy | 627.5, 363.6 px |
| distortion | k1 −0.369, k2 0.136 |
| field of view | ~85° × 55° (alpha: 62°) |
| RMS | 1.28 px |

- The RMS error is evenly spread, and an every-frame solve agrees within 3 px, so the solve is stable.
- It is now the GC2093's family calibration (`CameraIntrinsics::beta()`).
- Calibration is done at 720p: it is a scaled readout of the sensor's only 1080p mode, so the intrinsics scale
  exactly.

### 8.3 Bugs found on the beta

- **Every tag goal refused with "the goal is 2.4 m away":** the 1.5 m check was applied to world-frame goals, so
  it measured the distance from where the robot *booted*. Only robot-frame goals are checked now.
- **First `goto tag`: 10–15 cm off.** One far, off-axis sighting carried all the angular error into the stance.
- **The tag gets lost at the end:** large gazes are clamped to the policy's head range. A gaze at the floor 13 cm
  ahead asked for 77° of head pitch and got 7°. Once the robot is on the footprints, the tag is under its head.

### 8.4 `goto tag`: final design and the remaining offset

The loop:

1. Scan the floor with the head and detect the tag.
2. Walk, in legs of at most 0.8 m, to a **staging pose 22 cm behind the footprints**, facing the tag.
3. Re-sight there, with the tag about 35 cm ahead and centred.
4. Accept the staging pose at 5 cm / 12°, with at most 3 rounds.
5. Walk the last 22 cm on that sighting.

The detection chain, all in `robotctl`, with no daemon changes:

- `media.frame` UYVY, Y plane;
- AprilTag C detector;
- undistortion with this robot's or its board family's intrinsics;
- `rotate` into the upright camera that `frames.camera` describes;
- planar homography to get the pose;
- `robot.state` (camera in trunk, IMU, odometry) to put it in the world.

Checks on the beta:

- **Leg FK is consistent with reality:** with the robot standing on the footprints, the feet come out 0.8° apart
  in heading and 79 mm apart.
- **IMU yaw is stable:** 0.2° drift in 20 s.
- **The vision is consistent:** seven head poses give the same tag 2 estimate to within ±2 mm and ±0.2°.
- **But the estimate is biased.** Robot on tag 0's footprints, tag 2 at about (0.427, 0, 0°):

  | | forward | left | heading |
  |---|---|---|---|
  | estimated | +0.433 m | −0.047 m | −6° |

  The bias is a rigid ~6–7° yaw. **The beta camera points about 6° left of where the alpha head model says.** At
  the staging distance that is about 4–5 cm to the robot's right, which matches the offset seen on the sheet.
  An earlier, independent placement showed the same −6.5°.

`robotd`'s journal also shows 12–23° heading misses at "goal reached" on every run. This fits the vision giving a
heading about 18° off in some sightings, more than the 6° measured statically. It is not explained yet.

---

## 9. Open items

1. **Beta camera mount** (separate branch + PR, like the intrinsics): add the beta head and camera extrinsics to
   the kinematics (`frames.camera`). Measure from 2–3 hand placements at different distances and angles to pin
   the yaw (about +6°), and check pitch and position. As a quicker stop-gap, a per-robot camera-yaw correction
   could be added to `goto tag`.
2. Explain the 12–23° heading misses logged at goal end: odometry foot yaw during the squaring step, paper
   slipping, or a vision heading that depends on the view.
3. Planner limits are still provisional (5 cm, 2 cm, 30°). Measure the trained policy's real envelope and
   retrain FootstepNet if it differs.
4. The runtime applies a 0.7 leg low-pass filter, but the policy is trained unfiltered. Try `legs_lowpass = 1.0`
   for placement accuracy.
5. Stick normalisation uses the pad's *default* full-stick values, not the robot's configured `[pad_drive]`.
6. Run the cross-target clippy and a dev-push build from CI. Here only a zig board build of `robotctl` was done.

---

## 10. How to

### 10.1 Train the footstep-tracking policy (this repo, branch `footsteps`; on a GPU machine)

```bash
uv run train Mjlab-Footsteps-Flat-Backlash-MicroDuck --env.scene.num-envs 64 --agent.max-iterations 5   # smoke test first
MICRODUCK_WARM_START=1 uv run train Mjlab-Footsteps-Flat-Backlash-MicroDuck --env.scene.num-envs 4096 \
  --init-checkpoint hf://pollen-robotics/microduck-training/bundles/velocity2/441tzs6d_3750 [--hf-jobs]
```

- **Time:** about 2.5 h for 6000 iterations on a 4090.
- **Watch in wandb:**
  - `Episode_Reward/footstep_placement` should rise;
  - `Metrics/footstep/placement_pos_err` should fall, to about 1.4 cm;
  - `steps_per_s` should stay ≈ `switches_per_s` (about 4). If they diverge, the policy is farming reward again;
  - `range_scale` reaches 1 at iteration 3000.
- **Export:** `uv run scripts/export.py Mjlab-Footsteps-Flat-Backlash-MicroDuck --checkpoint-file <model_N.pt> --onnx-file <out.onnx>`.
- **Check before the robot:** the headless walk to a goal in `infer_policy` (§4.3, §4.4). Expect about 5–7 mm
  placement error and no falls.

### 10.2 Train the planner (fork `pollen-robotics/footstepnet_envs`, branch `microduck`)

```bash
uv sync && uv run --group dev pytest
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python train_sbx.py --algo crossq \
  --env microduck-footsteps-any-obstacle-multigoal-v0 --conf hyperparams/crossq.yml \
  -tb logs/tb --eval-freq 100000 --eval-episodes 50 --save-freq 500000
uv run python microduck/evaluate.py [<run>/best_model.zip] [--headless --episodes 300]
uv run python microduck/export_onnx.py <run>/best_model.zip --out footstepnet.onnx
```

- **When to stop:** once the eval reward stops improving, around 0.5 M steps.
- **Other step limits:** edit `OPTIONS` in `envs/microduck.py`, under a new env id.
- **Export check:** the export stops itself if the ONNX or the planner disagree with the trained model.

### 10.3 Publish

- **Where the robot looks:** `footsteps.onnx` (policy) and `footstepnet.onnx` (planner) in the Hub repo the runtime
  fetches from (`FOOTSTEPS_REPO` in `robotd-params`; today `apirrone/microduck-footsteps`).
- **Private copies:** upload to the `pollen-robotics/` repos too.
- **Training checkpoints:** the `.pt` files go into a training bundle (`uv run share-training`), never into a policy
  repo.

### 10.4 Use it

- **In simulation:** `infer_policy --footsteps`, see §4.4.
- **The planner alone:** `microduck/evaluate.py` in the fork, or `FootstepPlanner` from Python (fork's README).
- **On the robot:**
  1. `scripts/dev-push.sh --docker --name <robot>` from the runtime repo, branch `footsteps`.
  2. `sudo robotctl configure` → `[policy] footstep_control` on.
  3. Press Start.
  4. Then: the stick (proportional steps), `robotctl robot footsteps <pattern.json>`, `robotctl robot goto X Y
     THETA [--foot left|right]`, or `robotctl robot goto tag ID [--look-only]`.
- **Robot logs:** `robotctl logs robotd | grep footstep` shows each goal or mark and its miss.
- **Printables:** the PDFs are in the Hub repo's `patterns/` and `tags/`. Print them at 100 %.

---

## 11. Where to find everything

| what | where |
|---|---|
| tracking policy: task, contract, sampler and analysis scripts, viewer, pattern sheets | microduck_rl, branch `footsteps` (`src/mjlab_microduck/footsteps.py`, `tasks/microduck_footsteps_env_cfg.py`, `tasks/mdp.py` Footsteps section, `scripts/footsteps_*.py`, `scripts/infer_policy.py --footsteps`) |
| tracking-policy training run | wandb `pollen-robotics/mjlab_microduck/m09310ur`; checkpoints on COACH (`192.168.10.148`) in `~/Pollen/microduck_rl/logs/rsl_rl/footsteps/2026-10-28_12-46-07_footsteps/` |
| exported policies | here, `policies/footsteps_m09310ur_{2250,3750,5999}.{onnx,pt}` (git-ignored, local only); 3750 is the one deployed |
| planner code and its guide | GitHub `pollen-robotics/footstepnet_envs`, branch `microduck` (`microduck/README.md`); local clone `~/Pollen/footstepnet_envs` |
| planner training runs (1: 10 cm, 2: 5 cm) | `logs/crossq/microduck-footsteps-any-obstacle-multigoal-v0_{1,2}` in the fork clone (with `logs/tb`) and on COACH in `~/footstepnet_microduck/footstepnet/logs/` (all git-ignored) |
| models on the Hub, private | `pollen-robotics/microduck-footstepnet` (planner ONNX + CrossQ checkpoint), `pollen-robotics/microduck-footsteps` (policy 3750 + planner + `patterns/` + `tags/`) |
| models on the Hub, public mirrors | `apirrone/microduck-footstepnet`, `apirrone/microduck-footsteps` (the one the robot fetches today) |
| robot runtime | GitHub `pollen-robotics/microduck`, branch `footsteps`: `duck-footstep-control/`, `robotd/src/control.rs`, `robotctl/src/tag.rs`, `scripts/footstep_tag_sheet.py`, docs `docs/design/robotd-design.md` §4.4.1 |
| beta camera calibration | PR #484 (`beta-camera-intrinsics`); recording `~/Pollen/microduck_vslam/data/sessions/20261028-162544-sky-gtc`, board file `boards/standard_charuco.yaml` there |
