#!/usr/bin/env python3
"""Object grasp v3: turn an og7 checkpoint into the seed of the orientation-aware run.

og7 was trained with the third twist slot always 0, so its obs normalizers hold mean 0 and variance ~0 for that
column, with a count of ~10^9 samples: loaded as is, the first non-zero angle is divided by ~0.01 (x100) and the
running statistics never move again. This script, for the angle column of the actor AND the critic:

  - sets the normalizer to mean 0, variance (training angle distribution), fixed from now on by the huge count;
  - zeroes the first-layer weights of the column (and their Adam moments): the seeded network computes exactly what
    og7 did, whatever the angle, and learns to use it from there;

and appends the v3 critic term ``object_axis`` (3 columns, last in the critic) with zero weights and a neutral
normalizer. Checked numerically (og7 vs seed on random inputs with the angle at 0). The column offsets are read
from the env's own observation manager (a 1-env build), not hard-coded.

  uv run python scripts/object_grasp_v3_seed.py <og7 model_6748.pt> <out.pt>
  MICRODUCK_WARM_START=1 uv run train Mjlab-ObjectGrasp-Flat-MicroDuck --agent.resume True \
      --agent.load-run <dir of out.pt> --agent.load-checkpoint <out.pt name> ...
"""

import argparse
import math

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck import legacy_ckpt
from mjlab_microduck.tasks import microduck_object_grasp_env_cfg as og

TASK = "Mjlab-ObjectGrasp-Flat-MicroDuck"


def term_offsets(env, group):
    om = env.observation_manager
    off, pos = {}, 0
    for name, dim in zip(om.active_terms[group], om.group_obs_term_dim[group]):
        d = int(torch.tensor(dim).prod())
        off[name] = (pos, d)
        pos += d
    return off, pos


def angle_variance() -> float:
    """Variance of the told angle under the training mix (long and compact shapes), by sampling."""
    g = torch.Generator().manual_seed(0)
    n = 200_000
    near = torch.rand(n, generator=g) < og.ANGLE_NEAR_PROB
    th = torch.where(near, (torch.rand(n, generator=g) * 2 - 1) * og.ANGLE_NEAR, (torch.rand(n, generator=g) - 0.5) * math.pi)
    th = th + (torch.randn(n, generator=g) * og.ANGLE_NOISE_STD).clamp(-og.ANGLE_NOISE_MAX, og.ANGLE_NOISE_MAX)
    th = torch.remainder(th + math.pi / 2, math.pi) - math.pi / 2
    return float(th.var())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    a_off, a_dim = term_offsets(env, "actor")
    c_off, c_dim = term_offsets(env, "critic")
    env.close()
    a_col = a_off["command"][0] + 2
    c_col = c_off["command"][0] + 2
    axis0, axis_d = c_off["object_axis"]
    assert axis0 + axis_d == c_dim, "object_axis must be the LAST critic term"

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    actor, critic = dict(ck["actor_state_dict"]), dict(ck["critic_state_dict"])
    assert actor["mlp.0.weight"].shape[1] == a_dim, (actor["mlp.0.weight"].shape, a_dim)
    c_old = critic["mlp.0.weight"].shape[1]
    assert c_old == axis0, f"source critic has {c_old} inputs, this env's critic without object_axis has {axis0}"
    var = angle_variance()
    for name, sd, col in (("actor", actor, a_col), ("critic", critic, c_col)):
        m, v = float(sd["obs_normalizer._mean"][0, col]), float(sd["obs_normalizer._var"][0, col])
        print(f"{name}: angle column {col}: og7 normalizer mean {m:.2e} var {v:.2e} -> 0, {var:.3f}")
        assert abs(m) < 1e-6 and v < 1e-6, "the angle input was not constant 0 in the source: not an og7 checkpoint?"
        sd["obs_normalizer._mean"] = sd["obs_normalizer._mean"].clone()
        sd["obs_normalizer._mean"][0, col] = 0.0
        for k, val in (("_var", var), ("_std", math.sqrt(var))):
            sd[f"obs_normalizer.{k}"] = sd[f"obs_normalizer.{k}"].clone()
            sd[f"obs_normalizer.{k}"][0, col] = val
        sd["mlp.0.weight"] = sd["mlp.0.weight"].clone()
        sd["mlp.0.weight"][:, col] = 0.0
    c_index = list(range(c_old))
    new_critic = legacy_ckpt.extend_state_dict(critic, c_dim, c_index)
    # function-preserving with the angle at 0 and the new critic columns anywhere
    for name, old, new, idx, col in (("actor", ck["actor_state_dict"], actor, list(range(a_dim)), a_col),
                                     ("critic", ck["critic_state_dict"], new_critic, c_index, c_col)):
        x = torch.randn(512, new["mlp.0.weight"].shape[1]) * 3.0
        x[:, col] = 0.0
        pre = lambda sd, x: ((x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + 1e-2)) @ sd["mlp.0.weight"].T + sd["mlp.0.bias"]
        err = (pre(old, x[:, idx]) - pre(new, x)).abs().max().item()
        x[:, col] = torch.rand(512) * 3 - 1.5
        err_any = (pre(old, x[:, idx] * torch.tensor([0.0 if i == col else 1.0 for i in idx])) - pre(new, x)).abs().max().item()
        print(f"{name}: max first-layer difference to og7, angle 0: {err:.1e}; any angle (og7 fed 0): {err_any:.1e}")
        assert err < 1e-4 and err_any < 1e-4
    out = dict(ck)
    out["actor_state_dict"], out["critic_state_dict"] = actor, new_critic
    if "optimizer_state_dict" in ck:
        a_shape = tuple(ck["actor_state_dict"]["mlp.0.weight"].shape)
        c_shape = tuple(ck["critic_state_dict"]["mlp.0.weight"].shape)
        assert a_shape != c_shape

        def zero_col(t, col):
            t = t.clone()
            t[:, col] = 0.0
            return t

        maps = {a_shape: lambda t: zero_col(t, a_col),
                c_shape: lambda t: legacy_ckpt._scatter_cols(zero_col(t, c_col), c_dim, c_index, 0.0)}
        out["optimizer_state_dict"] = legacy_ckpt.extend_optimizer_state(ck["optimizer_state_dict"], maps)
    out["v3_seed"] = {"source": args.src, "actor_angle_col": a_col, "critic_angle_col": c_col, "angle_var": var,
                      "critic_appended": [axis0, c_dim]}
    torch.save(out, args.out)
    print(f"seed -> {args.out} (critic {c_old} -> {c_dim})")


if __name__ == "__main__":
    main()
