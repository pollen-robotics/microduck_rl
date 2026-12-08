# AGENTS.md

RL training environments for Microduck — a ~800 g, ~25 cm tall bipedal
robot with 14 Dynamixel XL330 servos — built on [mjlab](https://github.com/mujocolab/mjlab)
(MuJoCo Warp) with PPO (rsl_rl). Policies are trained here at 50 Hz, exported to
ONNX, and deployed by the runtime in the `pollen-robotics/microduck` repo on
the real robot. Sim2real transfer
is the whole point: every convention below exists because breaking it produced a
policy that worked in the viewer and failed on hardware.

## Commands

```bash
uv run list-envs                                    # live task registry
uv run train <TASK_ID> --env.scene.num-envs 4096    # train (add --hf-jobs for Hugging Face Jobs)
uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max_iterations 5   # SMOKE TEST — always run first
uv run play <TASK_ID> --wandb-run-path <entity/project/run_id>
uv run scripts/export.py <TASK_ID> --wandb-run-path <...>   # → ONNX (bakes obs normalizer — mandatory path)
uv run publish --task <TASK_ID> --wandb-run-path <...> --checkpoint N --repo <user>/microduck-<name> --kind episodic --duration-s 4.0
                                                    # → HF Hub repo (policy.onnx + schema-2 manifest.json + README) the daemon loads via `robotctl policy add`
                                    #   add --share-training to also bundle the training checkpoint (opt-in, see below)
uv run share-training --wandb-run-path <...> --checkpoint N [--onnx hf://<policy-repo>/<file>.onnx]
                                    # → training bundle (full .pt + provenance + teachers) in <owner>/microduck-training
uv run train <TASK_ID> --init-checkpoint hf://<owner>/microduck-training/bundles/<exp>/<run>_<iter>
                                    # resume from a bundle (MICRODUCK_WARM_START=1 to warm-start another task)
uv run scripts/infer_policy.py --walking out.onnx   # CPU MuJoCo deployment rehearsal (BAM M6 actuators + command delay as in training; --no-bam = XML PD;
                                    #   --plastic-gears for policies trained with MICRODUCK_PLASTIC_GEARS=1)
                                    #   macOS: `uv run mjpython scripts/infer_policy.py ...` (the viewer needs mjpython).
                                    #   A 61->14 policy on a model with a `mouth` joint drives the 14 others;
                                    #   the mouth holds --mouth (rad, default 0.0). Action size read from the ONNX.
                                    #   A 65->15 policy's mouth follows the daemon's owner (ONNX metadata `mouth`):
                                    #   robot when absent = the mouth holds --mouth; --mouth-owner policy overrides.
MICRODUCK_PLASTIC_GEARS=1 uv run train <TASK_ID> ...   # opt-out: plastic-gear XL330 on all 14 joints (default = 5 metal-gear joints, see Invariants)
uv run --with pytest pytest tests/
```

A 5-iteration smoke test at 64 envs catches ~95% of config errors for cents.
Never launch a long run without one.

## Repo map

- `src/mjlab_microduck/tasks/mdp.py` — ALL custom MDP functions (rewards, events,
  observations, commands, curricula). Add new functions here, grouped by task.
- `src/mjlab_microduck/tasks/microduck_*_env_cfg.py` — one cfg module per task
  family. `microduck_velocity_env_cfg.py` is the main walking recipe AND the
  shared base (robot, DR, obs, commands) other envs build on or mirror.
- `src/mjlab_microduck/tasks/__init__.py` — task registration (base + `-Backlash-` variants).
- `src/mjlab_microduck/tasks/backlash.py` — wraps any env cfg into its backlash twin.
- `src/mjlab_microduck/robot/microduck_constants.py` — robot cfgs, HOME frame, BAM actuator cfg.
- `src/mjlab_microduck/robot/microduck/` — MJCF exports from Onshape
  (onshape-to-robot, one `config_mjcf_*.json` per model) + scenes + `add_backlash.py`.
  **Rebuilt 2026-12 (branch `mjcf-final-export`) from the final production CAD**
  (15 joints incl. `mouth`, see "MJCF export" below). Only TWO models are exported
  from Onshape: `robot_allcollisions.xml` and `robot_allcollisions_rollers.xml`
  (separate roller-skate assembly: roller_blade + 4 passive wheels
  `passive_{L,R}{F,R}_wheel`, all spinning +y; the RR mate exports −y, flipped by
  a sed in its config). `derive_variant.py` generates every other model and scene
  from them and verifies them (identical physics, exact collision sets, rollers
  == allcollisions outside the feet): `walk` (soles; legs + power_support
  self-collision only), `groundcontact` (soles, battery, hip_l, legs, head shells,
  jaw: the 2026-09 set), `groundcontact_rollers` (same with tires instead of
  soles), and the `_backlash` twins (`add_backlash.py`, 2°, every servo incl. the
  mouth; wheels untouched). Never hand-edit a generated file. In `allcollisions`
  every exposed part collides; XL330 housings (meshes `xl330_pg` / `xl330_mg`) are
  named `*_servo_collision` by `name_servo_collision_geoms` → VelStand's
  servo-impact sensor.
- `src/mjlab_microduck/actuator/friction_dr_bam.py` — BAM actuator + friction DR + backlash encoder + per-joint servo models.
- `src/mjlab_microduck/bam_servos.py` — per-joint BAM models (metal / plastic gears), torch-free so `infer_policy.py` shares it.
- `src/mjlab_microduck/export.py` — the ONNX export (normalizer baked in); `scripts/export.py` wraps it.
- `src/mjlab_microduck/publish/` — `uv run publish`: schema-2 manifest builder + ONNX shape/smoke
  gate + Hub upload; `training.py` = `uv run share-training` (training bundles).
- `src/mjlab_microduck/checkpoints.py` — checkpoint specs (`hf://...` bundles or local paths), the
  `--init-checkpoint` train flag, used by train / export / distillation teachers. Contract = `docs/policy-manifest.md` in the `microduck` repo; only
  constant-command episodic/perpetual policies are publishable (phase/posture-flag are the set's).
- `scripts/` — export wrapper, infer, sim2real comparison, wandb helpers.
- `tests/` — cfg-invariant and mdp-function regression tests (CPU, no GPU needed).

## MJCF export (Onshape → MuJoCo) — the procedure

The model IS the sim2real contract: re-exports are verified against the
previous model before anything else touches them.

- **Export**: the user runs the official onshape-to-robot app in Onshape with the
  repo config (`config_mjcf_<variant>.json`; the app ignores `additional_xml` /
  `post_import_commands`) and hands over the zip (robot.pkl + raw meshes). Then
  locally, in a scratch copy holding the pkl, raw `assets/`, the config (copied
  to `config.json`) and the `additional_xml` files:
  `PATH="/opt/homebrew/opt/gnu-sed/libexec/gnubin:$PATH" uvx --from onshape-to-robot --with pymeshlab onshape-to-robot --convert .`
  (post_import_commands are GNU sed; macOS needs `brew install gnu-sed`).
  Copy `robot_<variant>.xml` + `assets/` into `microduck/`; delete the app's
  `scene.xml` / `robot.pkl`. Keep the zip: `--convert` needs the RAW meshes.
  The two exports share most meshes; keep ONE copy (the allcollisions one) and
  add only the roller-specific meshes (they differ by float noise between the
  two Onshape assemblies).
- **`ignore` rules are baked into robot.pkl by the app**: `--convert` does not
  re-apply them, so an `ignore` change needs a new app export. They match the
  Onshape instance name (lower-cased, last `<n>` dropped, fnmatch — use `?` for
  separators, e.g. `shaft?sleeve*`), never the XML name, and can't target one
  instance of a repeated part (e.g. one servo). Ignored parts keep mass/inertia.
- **Mass**: every part has a weighed Onshape mass override; onshape-to-robot reads
  overrides (verified on left_shell: mass, CoM and inertia exact). A part
  exported with mass 0 means Onshape returned no mass for it (2026-12: the
  speaker had an override but no material). Always compare the export's total
  mass / CoM / inertia with the Onshape assembly's Mass properties.
- **Joint signs**: a new CAD document once exported EVERY joint axis inverted;
  fixed with the `_inv` suffix on the Onshape mate connectors. Always compare
  joint axes and ranges with the previous model (and the daemon: mouth −5° closed,
  +30° open).
- **Collision cost**: MuJoCo collides meshes as convex hulls. `additional.xml`
  caps hulls at 64 vertices (`<mesh maxhullvert="64"/>`: CPU step 51 → 37 µs,
  median hull error 0.25 mm, max 1.7 mm). Parts whose hull lies inside another
  same-body hull are collision-disabled (`ignore: collision`), internal parts
  fully ignored.
- **Phantom self-contacts**: hulls of U-shaped parts (jaw, neck_pitch bracket)
  swallow neighbours → permanent fake contacts. Measure in the air at every
  keyframe with the mouth at −5/0/+30° and exclude only pairs that touch in
  EVERY pose (`allcollisions_contacts.xml` documents each one).
- **After installing a re-export** (either model): `uv run python src/mjlab_microduck/robot/microduck/derive_variant.py`
  regenerates walk / groundcontact / rollers / backlash models and scenes (keyframes come
  from `scene_allcollisions.xml`); a variant part name that matches nothing is an
  error (the old groundcontact config silently ignored misnamed parts).
- **Checks before installing a re-export**: zip config == repo config; physics
  (body masses, inertias, joint axes/ranges/positions, sites) identical to the
  previous model except where the CAD changed on purpose; every sed took effect
  (trunk z, foot geom names, power_support, head_camera, tof parallel to head_camera); colliding/visible part
  lists as intended; no permanent self-contacts; CPU step time vs before.

## Invariants — do not break these

- **Obs layout is 65D (actor) and shared across the whole policy family** so
  policies are hot-swappable in the runtime: 51 base proprioception (15 joints)
  + 13D command block `[twist(3), head_pose(4), body_pose(6)]` + the mouth
  command (1, LAST), in that order → 15 actions. Every index lives in
  `src/mjlab_microduck/layout.py`; import it, never write a raw obs/joint index.
  An env that doesn't use a command slot ZERO-PADS it (keep the obs term,
  sample tiny ranges) — never delete a slot. Every env calls
  `microduck_mdp.add_mouth_command(cfg)` right after its body_command term
  (tests/test_mouth_layout.py checks all registered tasks).
- **The mouth is a policy joint (since 2026-12).** The runtime writes the mouth
  target into the mouth command slot (talking, emotions); the policy moves the
  mouth (`mouth_tracking` reward, fast resampling) while keeping its balance.
  The IDLE mouth command is CLOSED (−5°, the daemon's "nobody drives the mouth"),
  not HOME (0): by design it squeezes what the mouth holds. Every env, tricks and
  ground pick included, trains with a live mouth command, and the daemon feeds
  skills the live command too.
  Legacy policies (61D → 14, before 2026-12) still exist on robots: the daemon
  tells the two families apart by the network's shape and holds the mouth
  itself under a legacy one; `infer_policy.py` does the same.
- **On the robot, the daemon writes the mouth servo unless the export says otherwise**
  (2026-12-08). Every export writes ONNX metadata `mouth` (`layout.MOUTH_OWNERS`): "robot"
  (default) = the daemon writes the mouth target to the servo itself, on the sound, discards
  action 9, and feeds the target back as the mouth's command and last action; "policy" = action 9
  drives the servo. Letting every 65 → 15 network drive the beak lagged the quacks and flapped
  while walking, so opt in (`export --mouth policy`, `publish --mouth policy`) only for a
  policy trained and checked to own it. The manifest's `mouth` mirrors the file; the daemon reads
  the file, and refuses any other value and "policy" on a 61 → 14 network.
- **The layout has a name and a model API.** Every export writes ONNX metadata
  `layout = layout.LAYOUT_NAME` ("mouth-v1"); the daemon refuses a network whose name is not the
  one it knows for that shape (untagged = judged by width). Change an input's or output's
  MEANING at the same width (joint order, mouth range/home, a padded slot put to use) → new
  name here AND in the daemon (`Family::layout`). `publish` manifests declare `model_api` 3 for
  65 → 15 (1 for legacy 61 → 14), so a pre-mouth daemon says "update the daemon first".
- **Legacy checkpoints load into 65D envs automatically** (mdp.py Patch 6,
  `legacy_ckpt.py`): actor/critic inputs are mapped per obs term, the mouth
  columns get zero weights + a neutral normalizer, the mouth action a zero
  output row, Adam moments alike — function-preserving, checked numerically on
  load. Legacy BC teachers (distill.py) are extended the same way and the BC
  loss skips the mouth action (`exclude_mouth`). So resumes / warm starts from
  pre-mouth runs keep working unchanged.
- **Joint layout** (15 servos = actuator order = action order, `layout.py`):
  0–4 left leg (hip_yaw, hip_roll, hip_pitch, knee, ankle), 5–8 neck/head
  (neck_pitch, head_pitch, head_yaw, head_roll), 9 mouth, 10–14 right leg.
  `_servo_joint_ids` refuses a model whose servo joints differ from
  `layout.JOINT_NAMES`. On roller/backlash models, passive joints INTERLEAVE —
  never hardcode joint indices in mdp functions; use the `_servo_joint_ids` /
  `_servo_joint_pos` helpers in mdp.py (identity on plain models, correct
  everywhere else), and regexes meaning "the legs" must exclude `mouth$` as
  well as neck/head.
- **Unactuated joints are all named `passive_*`** (wheels, backlash hinges).
  Every actuator/obs/reward selector uses `^(?!passive_).*` — keep the prefix
  convention when adding joints, and new `passive_` regexes must not
  accidentally match backlash joints (`^passive_.*wheel`, not `^passive_.*`).
- **Actuators are BAM** (voltage-controlled XL330 model, friction computed by
  the actuator). Two consequences: any STANDALONE env cfg must register the
  `expand_bam_friction_fields` startup event, and joint-friction DR must scale
  the actuator's `friction_scale` — `dof_frictionloss` is zeroed under BAM, so
  randomizing it is a silent no-op.
- **Servo models are per joint, in ONE actuator group.** Metal-gear XL330
  (`xl330m288t-MG`, with the V4 firmware's 1 A supply current limit) on
  `METAL_GEAR_JOINTS_EXPR` (hip pitches, knees, neck pitch), plastic-gear `xl330`
  elsewhere, via `per_joint_motors`. Never split them into two BAM actuator
  groups: each group samples its own battery voltage and sag, so the joints would
  run on two different batteries. BAM parameters are `(J,)` tensors / arrays at
  runtime — never modify one in place (BAM's own `compute_frictions` did, and
  friction grew every step on the CPU path).
- **Metal gears are the default servo model; all-plastic is an env-var opt-out.**
  Production robots have metal-gear XL330-M288-T on exactly 5 joints: left/right
  `hip_pitch`, left/right `knee`, `neck_pitch` (the other 9 are plastic gears).
  Every task trains against that mix unless `MICRODUCK_PLASTIC_GEARS=1` (also
  `true`/`yes`) is set, which gives plastic-gear `xl330` on all 14 joints — the
  setup every policy before the metal-gear model was trained with. Metal-gear
  policies also run on all-plastic robots, so there is normally no reason to opt
  out; it exists for A/B comparisons and for reproducing/resuming older runs.
  Mechanics and footguns:
  - The flag lives in `robot/microduck_constants.py` (`PLASTIC_GEARS`,
    `METAL_GEAR_PER_JOINT_MOTORS`) and is read ONCE AT IMPORT, so set it in the
    environment of the command — not via a tyro CLI arg, not mid-process. Locked
    by `tests/test_gear_models.py` (subprocess per case for that reason).
  - `--hf-jobs` forwards it to the job (`hf_jobs.py`, like `MICRODUCK_WARM_START`).
    Any new launcher (scripts, sweeps) must forward it too, or the remote run
    silently trains metal gears.
  - It is NOT stored in checkpoints. Resuming / warm-starting / `--init-checkpoint`
    of a plastic-gear run without the variable switches that run to metal gears.
    The run's env cfg (wandb config) records which one it was: actuator
    `per_joint_motors` empty = plastic, the regex/`xl330m288t-MG` pair = metal.
  - `play` follows the variable too (sim dynamics only; the ONNX is unaffected).
    `scripts/infer_policy.py` does not read it: pass `--plastic-gears` there.
    `infer_policy.BAM_PER_JOINT_MOTORS` must equal `METAL_GEAR_PER_JOINT_MOTORS`
    (test-locked in `tests/test_infer_policy_bam.py`).
  - If the production servo mix changes, edit `METAL_GEAR_JOINTS_EXPR` AND
    `BAM_PER_JOINT_MOTORS` in `infer_policy.py`, and update the 5-joint test.
- **Obs normalization is ON** → the normalizer must be baked into the ONNX.
  `scripts/export.py` does this; in-sim play hides the bug (it applies the
  normalizer anyway), so never hand-convert a checkpoint.
- **Policies are UNFILTERED** (no action low-pass in training). Don't add EMA
  filtering without a matched runtime flag and a transfer test — trained-with /
  deployed-without (either direction) breaks transfer.
- **Domain randomization must not accumulate across resets.** mjlab 1.3.0's
  `dr.*` ops with `operation="add"/"scale"` are natively non-accumulating (they
  re-read compile-time defaults); custom DR functions must restore-then-apply.
  An accumulating CoM randomizer once degraded every long run for months.
- If an obs is remapped to a sensor view (backlash encoder, bias), any tracking
  REWARD on the same quantity must measure the same view — otherwise the policy
  is punished for correcting what it sees.
- `-Backlash-` task variants must mirror their base task's robot model
  (walk / groundcontact / rollers) so backlash A/B comparisons are unconfounded.

## Building a new env — the workflow

1. **Pick the closest template** and build on it, don't start from scratch:
   locomotion → the velocity recipe; episodic trick ending in a pose →
   standup; commanded two-state → sitstand; dynamic maneuver → roulade
   (read its cfg docstring — it encodes a 5-run lesson arc). Building on
   `make_microduck_velocity*_env_cfg` keeps DR / obs / noise / delays in sync
   for free; if you build standalone from mjlab's base template, you must port
   the whole DR + obs-noise + NaN-guard stack yourself (grep for what velocity
   wires: `_safe` critic obs terms, `nan_state` termination with sensor_names,
   `expand_bam_friction_fields`, encoder bias, IMU misalignment).
2. **Verify physics assumptions in sim BEFORE training** — this is the single
   biggest time-saver:
   - A target/rest pose must be a stable equilibrium: hold its ctrl for 3 s
     from noisy inits and check TILT, not just height (a settle test that only
     records z reports fallen states as "resting fine").
   - Measure target heights off the actual robot in sim (e.g. trunk z under a
     standing policy), never carry them across model revisions. A 5 mm-wrong
     STAND_Z once turned the goal into an impossible target for days.
3. **Config conventions**: `ENABLE_*` toggles + tuned constants at the top of
   the cfg file; factory `make_..._env_cfg(play: bool, rough: bool)`; register
   in `tasks/__init__.py` (+ the `_BACKLASH_TASKS` table if applicable); own
   `RslRl...RunnerCfg` with a distinct `experiment_name`. Symmetry mirror-loss
   is available (61D table in `symmetry.py`) — OFF by default, never for
   asymmetric tasks.
4. **Write cfg tests** (see `tests/test_*_cfg.py`): joint indices resolve on
   the actual model, reward weights have the intended sign, gates open/closed
   where expected. These run on CPU and lock in the invariants.
5. **Smoke test** (64 envs, 5 iters): builds, steps NaN-free, obs is 61D,
   every reward term computes, ONNX exports.
6. Train, watch the log (below), and expect 2–5 iterations of reward-hacking
   whack-a-mole — that's normal, the lessons below shortcut most of it.

## Reward design — rules that were each learned the hard way

- **Sign convention (bit four envs):** mdp.py has two penalty styles. mjlab-base
  cost functions return ≥ 0 → negative weight. Self-negating microduck functions
  (`*_penalty`, `*_l1` returning ≤ 0) → POSITIVE weight. A negative weight on a
  self-negating penalty double-negates into a reward for the violation, and the
  policy will farm it (butt-hopping, crash-sits). **The infallible check: on
  every run, every `Episode_Reward/<penalty>` in wandb must be ≤ 0.**
- **RL optimizes the letter of the reward.** Every under-specified degree of
  freedom will be exploited (ballistic whip instead of a roll, shoulder-roll
  instead of sagittal, head-tripod instead of standing). Encode what counts as
  the maneuver in hard state-based gates (support contact, orientation-axis
  checks, latches), not in small penalty nudges.
- **No jackpots:** any "reach X" reward must be rate-limited or slewed.
  Arriving early at a goal state that then pays per-step is a jackpot that
  buys arbitrary violence. For commanded transitions, track a slewed internal
  target (constant-rate blend) — being ahead of the ramp pays zero, so slow IS
  the argmax. Speed-cap penalties alone integrate to a bounded cost and lose.
- **Never gate a positive reward on being in a bad state** (fallen, low) — the
  policy parks in the cheapest qualifying pose and farms it. Use
  potential-based shaping instead (pay Δprogress, e.g. Δcos(tilt): rising pays,
  holding pays zero, unfarmable). For rest tasks, audit each positive term
  against every stable flop (on back / face / side): if flopping keeps most of
  the stack, the policy will flop.
- **Episodic pose-landing tasks:** single fixed target from t=0 (Gaussian + L1
  on joints and height, generous std) + |a_z| impact penalty + two-layer
  upright — NOT keyframe/waypoint trajectories (the policy camps at
  waypoints). The path is what RL is supposed to discover.
- **Regularizers come in two kinds.** Motion-blockers (body_ang_vel,
  angular_momentum, pose std) penalize what a dynamic motion physically
  requires — keep them LOW for dynamic tasks. Smoothness (action_rate,
  joint_torque_rate) damps jitter without blocking slow big motions — safe to
  weight, but introduce it AFTER skill discovery (curriculum from ~0): any
  attempt-tax active while a hard skill is being explored makes "do nothing"
  win. Slow careful tasks (reaching) want heavier smoothness than walking.
- **Compare reward mass, not weights, when copying regularizers between envs.**
  PPO sees relative advantage: the same action_rate weight is 4× weaker under a
  4×-larger positive task stack.
- **Tracking Gaussian std:** ≈ the error you still care about, not the max
  error — too loose has no gradient at small errors. BUT before tightening,
  ask whether the error is escapable by the policy or inherent to the behavior
  you want (a 38%-of-body-mass head MUST oscillate while walking; a tight
  instantaneous head-tracking std taxed walking so hard the policy stood
  still). Price only the escapable part — e.g. L1 on a 1 s EMA charges DC bias
  and lets oscillation cancel.
- **Multiplicative composites beat additive sums at goal states:** when an
  additive stack has a compromise basin (80% of every term via a lean), a
  product of Gaussians collapses on any single deficient factor — but pick stds
  wide enough that the CURRENT policy scores visibly, or the gradient is
  invisible and nothing changes.
- **Joints parking on hard limits:** fix with a qpos-side limit-proximity
  penalty on the offending joints; the stock `dof_pos_limits` only fires in the
  last ~7.5% of range, and command-side penalties don't work (wide ctrlrange is
  intentional — low-kp servos need overshoot).

## Commands, observations, dead weights

- **A command input that is never non-zero has dead weights forever.** Every
  command slot keeps a small non-zero sampling range from step 0 (even at
  reward weight 0) so its input neurons stay alive for later curricula.
- **Zero-command behavior must be explicitly trained** (`zero_command_prob`-style
  exact-zero sampling): uniform sampling essentially never produces the all-zero
  command, which is exactly the deployment idle state.
- Rare-but-important command regions need explicit buckets — e.g. turn-in-place
  (`rel_turn_in_place_envs`): independent uniform sampling made spinning ~2% of
  experience and it never trained.

## Curricula

- Steps are env steps: `iteration × 24` (`NUM_STEPS_PER_ENV = 24`).
- Use the proven split: `microduck_mdp.reward_weight` for weight schedules, a
  dedicated params-curriculum for command/event ranges. `mdp.reward_weight` is
  a step function, not an interpolation — discretize ramps into stages.
- Mutate term cfgs via the managers (`env.event_manager.get_term_cfg(...)`),
  never `env.cfg.events[...]` — managers deepcopy their cfg at init, so writes
  to `env.cfg` are silent no-ops (this also bites eval scripts that force
  spawn states).
- **Phase-align every stage with what the policy has actually learned**: don't
  harden spawn mixes before the current slice consolidates; don't introduce
  taxes before the skill exists. When a wandb metric steps DOWN exactly at
  curriculum stage boundaries, the pacing is wrong — stretch stages or move
  the introduction later, never earlier.
- Reverse-curriculum spawns (starting episodes partway through the maneuver,
  including nearly-done) are the reliable fix for "learns the start, never the
  last mile" — the frontier otherwise gets no on-policy data.

## Training ops & reading a run

- wandb project `mjlab_microduck`; logs in `logs/<experiment_name>/`; resume
  with `--agent.load-checkpoint model_XXXX.pt --agent.resume True`.
- **Warm start ≠ resume.** mjlab's runner stores `common_step_counter` in the
  checkpoint and restores it (plus the iteration) on load, so loading another
  task's checkpoint jumps every step-based curriculum to its final stage in
  iteration 1. Prefix `MICRODUCK_WARM_START=1` (mdp.py Patch 5, forwarded to HF
  Jobs) to restart both at 0 while keeping weights/normalizer/optimizer. Also
  collapse the inherited curricula of the SOURCE task to their final stage in
  the target cfg (see `_collapse_curricula_to_final` in velstand) — the loaded
  policy was trained under those conditions. Only warm-start across tasks with
  compatible normalizers (the stand expert's twist std is 0.005: never seed a
  walking env from it).
- Deployed-policy provenance: ONNX exported since 2026-10-27 carry it in their metadata
  (`run_path`, `task_id`, `checkpoint`, `checkpoint_sha256`); older Hub files carry only
  `run_path=None`. The training bundles in
  `pollen-robotics/microduck-training` record it (`onnx[]` in each `bundle.json`, matched by sha256).
  For an ONNX not bundled yet, `scripts/find_onnx_source.py` finds the run
  by exact weight match against wandb checkpoints (2026-09: walk =
  441tzs6d@3750, stand = 69u48n8l@9750; Hub velstand v7 = v9 (current) = j4i6yoq2@1250,
  lineage in `docs/velstand_policy.md`, sitstand in `docs/sitstand_policy.md`).
- Watch per-iteration: mean reward rising AND episode length behaving as the
  task demands; every penalty term ≤ 0; the MAIN task term actually growing
  (total reward can rise purely on regularizers while the trick never happens).
  `Episode_Reward/<term>` logs the WEIGHTED value — a term at weight 0 reads 0
  regardless of behavior, so interpret against the weight schedule.
- Budgets: simple episodic tricks ≈ 1000 iters at 4096 envs; gaits and
  curriculum-heavy recovery need 4000–6000.
- **Measure before theorizing.** When a run "fails", run a headless eval of the
  actual checkpoint (per-spawn-type batteries, end-state clusters, angular-rate
  profiles) before changing rewards: past "failures" turned out to be early
  checkpoints, a success criterion splitting one behavior cluster in half, and
  a pay cap fighting measured physics. Sim metrics can pass while the video
  fails the human eye — watch the video AND check which geom/axis touches.
- Report what rollouts actually show ("rolls but face-plants 1 in 3"), not
  "it works!". The user decides when it's good enough.

## Sharing training checkpoints (training bundles)

Full reference: `docs/training_checkpoints.md`. The rules an agent must follow:

- **Opt-in, always.** Never upload a checkpoint (or flip a bundle repo public) unless the user asked
  for it in this session. `publish` shares nothing extra without `--share-training`;
  `share-training` creates repos private unless `--public`.
- **Never put `.pt` files in a policy (ONNX) repo.** Bundles live in a separate repo,
  `<owner>/microduck-training`, one folder per `bundles/<experiment>/<run>_<iter>/`.
- **When a policy is updated on the Hub** (via `publish`, or by hand in
  `pollen-robotics/microduck-policies`) and the user wants the checkpoint shared: run
  `share-training` on the exact checkpoint with `--onnx <the deployed file>`. It refuses to record
  an ONNX whose actor weights do not match bit-exact — if it refuses, the provenance is wrong;
  find the right checkpoint with `scripts/find_onnx_source.py`, never drop `--onnx` to make it pass.
  Tag like the policy set (`--tag velstand-v9`).
- **Teachers come along automatically** (read from the run's own `bc_cfg`), so a velstand bundle is
  trainable without wandb access. Do not hand-upload teachers.
- **Bundles are immutable** (keyed by run + iteration; a different checkpoint under an existing id
  is refused). Only `onnx` records merge into an existing bundle.
- **Loading:** `--init-checkpoint <spec>` replaces `--agent.resume` + `--wandb-run-path` (both is an
  error); it RESUMES (curricula continue). Cross-task = warm start: prefix `MICRODUCK_WARM_START=1`
  (see "Warm start ≠ resume" above). Check out the bundle's `code.commit` (+ `uncommitted.diff`) first.
- `--checkpoint-file` of `share-training` (no wandb) records this checkout's HEAD as provenance and
  refuses a dirty tree: commit and push before sharing.

## Sim2real footguns (cost real debugging weeks)

- A fresh `uv sync` is the ground truth (HF Jobs run one): anything that only
  works via manually-installed local packages will die remotely. Keep
  `pyproject.toml` honest.
- **Wheels are per-architecture.** On linux-`aarch64` (DGX Spark / GB10) PyPI's
  torch wheel is CPU-ONLY (`2.9.1+cpu`, `torch.version.cuda is None`), so
  `torch.cuda.device_count() == 0` and mjlab's `select_gpus()` indexes an empty
  list → `IndexError` before iteration 0. `[tool.uv.sources]` routes torch to
  the cu129 index for `aarch64` only (cu129 matches the CUDA toolkit warp
  bundles; x86_64/HF Jobs stay on PyPI). Two silent break points, both locked
  by `tests/test_aarch64_cuda_torch.py`: torch must stay a DIRECT dependency
  (uv applies `[tool.uv.sources]` to direct deps only — deleting the
  redundant-looking `torch==` pin makes the routing a no-op), and the pin must
  stay `==`, since the CUDA index carries newer builds than PyPI (a `>=`
  silently dragged torch 2.9.1 → 2.13.0).
- Physics-aligned limits: a 25 cm robot tumbles at 3.5–5.5 rad/s NATURALLY —
  don't impose human-scale speed intuitions via caps; put anti-violence
  pressure on impacts and thrash (|a_z|, action_rate, support gates), not on
  rotation speed.
- IMU DR is zero-centered — it trains tolerance to misalignment magnitude, and
  CANNOT compensate a systematic mounting bias (that's a runtime calibration).
- **The BAM command delay is part of the policy's world.** Training delays the
  position target 3–6 PHYSICS steps (15–30 ms, `delay_min_lag`/`delay_max_lag`).
  Without it velstand stands still in the CPU rehearsal (0.00 m/s for a
  0.2 m/s command); with it, it matches the warp bench. `infer_policy.py` applies
  it by default (`BamCommandDelay`, test-locked to the training cfg); its
  `--delay` is a different thing (policy actions, in 20 ms policy steps).
- Real deployments hot-swap ONNX policies (walk / stand / trick) with a shared
  obs contract — rehearse in `scripts/infer_policy.py` before touching the
  robot, with the correct command-slot writes (a posture flag lives in the
  twist vx slot; feeding all-zeros means "stand", which looks like "policy
  ignores the button").
