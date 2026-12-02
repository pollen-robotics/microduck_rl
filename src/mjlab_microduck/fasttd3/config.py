"""FastTD3 hyperparameters.

Defaults = the reference's IsaacLab locomotion recipe (fast_td3/hyperparams.py:
BaseArgs <- IsaacLabArgs <- IsaacVelocityFlatG1Args / IsaacVelocityFlatH1Args), which is the
closest published setting to an mjlab velocity task (GPU-parallel, dt-scaled rewards,
time-out truncations, asymmetric critic). Every deviation is marked DEVIATION with the reason.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FastTD3Config:
    # --- run ---------------------------------------------------------------------------------
    num_envs: int = 4096  # IsaacLabArgs.num_envs
    seed: int = 1
    device: str = "cuda:0"
    total_env_steps: int | None = None
    """Stop after this many TRANSITIONS summed over envs (= vector steps * num_envs, PPO's 'frames')."""
    max_wall_hours: float | None = None
    """Stop after this much wall-clock (includes env construction-free training loop time only)."""
    max_iterations: int | None = None
    """Optional stop in vector env steps (FastTD3 'global_step'); IsaacVelocityFlatG1 uses 50_000."""

    # --- algorithm (reference values in comments) ----------------------------------------------
    gamma: float = 0.99  # BaseArgs (IsaacLab keeps 0.99; Playground uses 0.97)
    num_steps: int = 8  # n-step return, IsaacVelocityFlat{G1,H1}Args
    num_updates: int = 4  # gradient updates per vector env step, IsaacVelocityFlat{G1,H1}Args
    policy_frequency: int = 2  # actor updated on updates i % 2 == 1 (2 of 4)
    tau: float = 0.1  # soft target update, BaseArgs
    batch_size: int = 32768  # TOTAL batch per update, sampled as batch_size // num_envs per env
    buffer_size: int = 1024 * 10  # PER-ENV capacity, IsaacLabArgs
    buffer_max_gb: float | None = None
    """DEVIATION (opt-in): cap the buffer's device memory; per-env capacity shrinks to fit.
    The reference assumes an 80 GB A100/H100; a 16/32 GB V100 at 4096 envs needs this."""
    buffer_obs_dtype: str = "float32"  # "float16" halves buffer memory (obs/actions only)
    learning_starts: int = 10  # vector steps before updates start, BaseArgs
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    weight_decay: float = 0.1  # AdamW, BaseArgs
    use_grad_norm_clipping: bool = False  # BaseArgs
    max_grad_norm: float = 0.0

    # exploration / target smoothing
    std_min: float = 0.001  # per-env exploration std sampled U(std_min, std_max), resampled at episode end
    std_max: float = 0.4  # IsaacLabArgs
    policy_noise: float = 0.001  # target policy smoothing std, BaseArgs
    noise_clip: float = 0.5

    # distributional critic
    num_atoms: int = 251  # IsaacLabArgs
    v_min: float = -20.0
    v_max: float = 40.0
    """DEVIATION: reference IsaacLab uses [-10, 10]. Microduck velocity-family PPO runs reach
    ~110 return over ~960-step episodes (athlete tfevents) = ~0.115/step (dt-scaled), so the
    gamma=0.99 value of a good policy is ~11.5 and of a strong one ~20+: [-10, 10] would saturate
    the top atoms. [-20, 40] keeps headroom for the head-pose / gait terms; watch Q/target_max."""
    use_cdq: bool = True

    # networks
    actor_hidden_dim: int = 512  # 512-256-128
    critic_hidden_dim: int = 1024  # 1024-512-256
    init_scale: float = 0.01
    obs_normalization: bool = True

    # action bound: env action = action_bound * clamp(a, -1, 1)
    action_bound: float = 1.5
    """DEVIATION: IsaacLabArgs.action_bounds = 1.0, but units differ per env. Here the joint_pos
    action term has scale 1.0 (no clip), so the action is a raw rad offset from HOME.
    Measured 2026-11-24: exports/athlete.onnx (PPO, velocity-family, same action term) run in
    Mjlab-Athlete-Flat-MicroDuck, 64 envs x 500 steps = 32k samples/joint: per-joint p99 |a| is
    0.37-1.02 for hips/head and 1.51 / 1.24 for knee / ankle; 99.73 % of all components are within
    +-1.5 (99.38 % within +-1.0, so 1.0 would clip the knee/ankle p99). Joint limits are
    -2.0..+2.0 rad around HOME for legs, so +-1.5 still allows the low-kp overshoot the ctrlrange
    is wide for, while the rare |a| > 1.5 PPO outputs are post-fall thrash. Note the exploration
    std is in normalized units: std_max 0.4 = 0.6 rad in joint space."""

    # numerics
    amp: str = "none"
    """DEVIATION: reference default is bf16 autocast. V100 (sm_70) has no bf16 -> default fp32;
    'fp16' = autocast + GradScaler; 'bf16' refused on compute capability < 8.0."""
    compile: bool = False
    """DEVIATION: reference compiles (reduce-overhead). Off by default: no Triton on Windows, and
    an unverified path on V100; turn on with --compile on Linux."""

    # env adapter
    truncation_obs: str = "terminal"
    """'terminal' (default): env built with auto_reset=False, the true terminal obs of a time-out
    is stored and bootstrapped from (exact). 'reset': auto-reset env, bootstrap from the post-reset
    obs (the reference's IsaacLab approximation; slightly cheaper per step)."""
    random_start_init: bool = True  # randomize episode_length_buf at start, like rsl_rl / reference

    # logging / checkpoints
    log_root: str = "logs/fasttd3"
    run_name: str | None = None
    log_interval: int = 24  # vector steps; 24 = one PPO iteration (NUM_STEPS_PER_ENV) for overlays
    save_interval: int = 2400  # vector steps (= 100 PPO iterations)
    export_onnx_on_save: bool = True
    resume: str | None = None
    resume_refill_steps: int = 100
    """After --resume the replay buffer is EMPTY (not checkpointed: GBs). Collect this many vector
    steps with the loaded actor before any update (the reference has no resume path)."""
    resume_critic_warmup_steps: int = 200
    """...then update only the critic for this many vector steps before actor updates resume.
    Without both, the restored actor follows a critic refit on a tiny buffer and collapses
    (measured: mean episode reward 14 -> 2 within 60 steps of resuming a 1200-step smoke run)."""
