"""Extend legacy (61-D obs -> 14 actions, no mouth) rsl_rl checkpoints to the
2026-12 layout with the mouth (65 -> 15, see layout.py).

Function-preserving: every legacy input column keeps its weights at its new
position, the new columns (the mouth's joint pos / vel / last action and the
mouth command, plus any critic term that grew) get ZERO first-layer weights
and a neutral normalizer (mean 0, var 1), and the new mouth action gets a zero
output row. The extended network therefore computes exactly what the legacy
one did, whatever the mouth inputs, and outputs mouth action 0 (= HOME).
verify_extension() checks that numerically before anything uses the result.

Used for
  - warm starts / resumes from legacy checkpoints (mdp.py Patch 6, automatic
    when the checkpoint's actor input is 61 and the env's is 65);
  - legacy BC teachers in distill.py (stand expert, walk anchor), whose mouth
    output is then excluded from the BC loss.

The optimizer's Adam moments are extended the same way (zeros for the new
entries), so a plain resume keeps its optimizer state.
"""

from __future__ import annotations

import torch

from mjlab_microduck import layout

NORM_KEYS = ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std")


def is_legacy_actor(sd: dict) -> bool:
    if "mlp.0.weight" not in sd:
        return False
    return (tuple(sd["mlp.0.weight"].shape[1:]) == (layout.LEGACY_OBS_LEN,)
            and _last_layer(sd)[0].shape[0] == layout.LEGACY_ACTION_LEN)


def _last_layer(sd: dict) -> tuple[torch.Tensor, torch.Tensor, str]:
    ks = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    k = f"mlp.{ks[-1]}"
    return sd[f"{k}.weight"], sd[f"{k}.bias"], k


def _scatter_cols(old: torch.Tensor, new_dim: int, index: list[int], fill: float) -> torch.Tensor:
    """old (..., n_old) -> (..., new_dim) with old[..., i] at new index[i], `fill` elsewhere."""
    out = torch.full((*old.shape[:-1], new_dim), fill, dtype=old.dtype, device=old.device)
    out[..., torch.as_tensor(index, device=old.device)] = old
    return out


def _scatter_rows(old: torch.Tensor, new_dim: int, index: list[int], fill: float) -> torch.Tensor:
    out = torch.full((new_dim, *old.shape[1:]), fill, dtype=old.dtype, device=old.device)
    out[torch.as_tensor(index, device=old.device)] = old
    return out


def extend_state_dict(sd: dict, in_dim: int, in_index: list[int],
                      out_dim: int | None = None, out_index: list[int] | None = None) -> dict:
    """Extend an rsl_rl MLPModel state dict (actor or critic): inputs to `in_dim`
    (legacy column i -> new column in_index[i]); outputs to `out_dim` (legacy
    output k -> out_index[k]) if given."""
    assert sd["mlp.0.weight"].shape[1] == len(in_index), (sd["mlp.0.weight"].shape, len(in_index))
    new = dict(sd)
    for k, fill in zip(NORM_KEYS, (0.0, 1.0, 1.0)):
        if k in sd:
            new[k] = _scatter_cols(sd[k], in_dim, in_index, fill)
    new["mlp.0.weight"] = _scatter_cols(sd["mlp.0.weight"], in_dim, in_index, 0.0)
    if out_dim is not None:
        w, b, k = _last_layer(sd)
        new[f"{k}.weight"] = _scatter_rows(w, out_dim, out_index, 0.0)
        new[f"{k}.bias"] = _scatter_rows(b, out_dim, out_index, 0.0)
        if "distribution.std_param" in sd:
            s = sd["distribution.std_param"]
            new["distribution.std_param"] = _scatter_rows(s, out_dim, out_index, float(s.median()))
    return new


def actor_maps() -> tuple[int, list[int], int, list[int]]:
    return layout.OBS_LEN, layout.legacy_obs_index(), layout.ACTION_LEN, layout.legacy_action_index()


def extend_actor(sd: dict) -> dict:
    in_dim, in_idx, out_dim, out_idx = actor_maps()
    return extend_state_dict(sd, in_dim, in_idx, out_dim, out_idx)


def group_legacy_index(term_names: list[str], term_dims: list[int]) -> tuple[int, list[int]]:
    """For an obs group of the NEW env (term names and flat dims, in order):
    (new group dim, new column of each legacy column). Legacy layout = the same
    terms without the mouth: `mouth_command` absent, every per-joint term
    (N_JOINTS wide) one joint narrower (mouth at layout.MOUTH)."""
    keep = [j for j in range(layout.N_JOINTS) if j != layout.MOUTH]
    out, pos = [], 0
    for name, d in zip(term_names, term_dims):
        if name == "mouth_command":
            pass
        elif d == layout.N_JOINTS:
            out += [pos + j for j in keep]
        elif d % layout.N_JOINTS == 0 and name.startswith("joint"):
            raise ValueError(f"obs term {name} has {d} = k x {layout.N_JOINTS} columns: map it explicitly")
        else:
            out += list(range(pos, pos + d))
        pos += d
    return pos, out


def extend_optimizer_state(opt_sd: dict, shape_maps: dict[tuple, callable]) -> dict:
    """Apply the parameter extensions to Adam moments, keyed by the legacy shape."""
    new = {"param_groups": opt_sd["param_groups"], "state": {}}
    for i, st in opt_sd["state"].items():
        st2 = dict(st)
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st and tuple(st[k].shape) in shape_maps:
                st2[k] = shape_maps[tuple(st[k].shape)](st[k])
        new["state"][i] = st2
    return new


def verify_extension(old: dict, new: dict, in_index: list[int], out_index: list[int] | None, n: int = 256) -> float:
    """Max |difference| between the legacy and extended networks' first-layer
    pre-activations (normalizer included) on random inputs whose extra columns
    are random too, plus the identity of every other layer and of the mapped
    output rows. Hidden layers are untouched, so equal first layers + equal
    output rows = identical outputs on the legacy actions."""
    gen = torch.Generator().manual_seed(0)
    w_old = old["mlp.0.weight"].float().cpu()
    in_dim = new["mlp.0.weight"].shape[1]
    x_new = torch.randn(n, in_dim, generator=gen) * 3.0
    x_old = x_new[:, in_index]

    def pre(sd, x):
        if "obs_normalizer._mean" in sd:
            x = (x - sd["obs_normalizer._mean"].float().cpu()) / (sd["obs_normalizer._std"].float().cpu() + 1e-2)
        return x @ sd["mlp.0.weight"].float().cpu().T + sd["mlp.0.bias"].float().cpu()

    # same normalizer eps on both sides; rsl_rl's eps does not matter for the comparison
    err = (pre(old, x_old) - pre(new, x_new)).abs().max().item()
    _, _, last = _last_layer(old)
    for k, v in old.items():
        if k.startswith("mlp.") and not k.startswith("mlp.0.") and not k.startswith(last + "."):
            assert torch.equal(v, new[k]), f"{k} changed"
    if out_index is not None:
        for suffix in (".weight", ".bias"):
            assert torch.equal(new[last + suffix][torch.as_tensor(out_index)], old[last + suffix]), last + suffix
    return err
