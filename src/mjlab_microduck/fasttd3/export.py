"""FastTD3 checkpoint -> ONNX, matching the PPO export contract (src/mjlab_microduck/export.py).

The PPO path (MjlabOnPolicyRunner.export_policy_to_onnx + rsl_rl _OnnxMLPModel) emits:
  input  "obs"     float32 [1, 61]   (static shape, dynamic_axes={})
  output "actions" float32 [1, 14]   (raw action = joint offset from HOME before the env's scale=1.0)
  opset 18, legacy exporter (dynamo=False), obs normalizer baked in.
We emit the same names/shapes/opset with `normalizer -> MLP -> tanh * action_bound`, so
scripts/infer_policy.py and scripts/dance_mujoco.py (which compute
`target = default_pose + action * action_scale`) run it unchanged.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from rsl_rl.modules import EmpiricalNormalization

from mjlab_microduck.fasttd3.networks import Actor, OnnxPolicy

OPSET = 18
INPUT_NAME = "obs"
OUTPUT_NAME = "actions"


def build_onnx_policy(actor: Actor, obs_normalizer: EmpiricalNormalization, action_bound: float) -> OnnxPolicy:
    return OnnxPolicy(actor, obs_normalizer, action_bound).eval()


def export_onnx(
    actor: Actor,
    obs_normalizer: EmpiricalNormalization,
    action_bound: float,
    onnx_path: str | os.PathLike,
    metadata: dict | None = None,
) -> Path:
    model = build_onnx_policy(actor, obs_normalizer, action_bound)
    onnx_path = Path(onnx_path).resolve()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(1, model.input_size),),
        str(onnx_path),
        export_params=True,
        opset_version=OPSET,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={},
        dynamo=False,
    )
    if metadata:
        from mjlab.rl.exporter_utils import attach_metadata_to_onnx

        attach_metadata_to_onnx(str(onnx_path), metadata)
    return onnx_path


def verify_onnx(onnx_path: str | os.PathLike, model: torch.nn.Module, obs: np.ndarray) -> float:
    """Max |onnxruntime - torch| over rows of `obs` ([N, n_obs]), run one row at a time (static batch=1)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    assert inp.name == INPUT_NAME and out.name == OUTPUT_NAME, (inp.name, out.name)
    worst = 0.0
    model = model.cpu().eval()
    with torch.no_grad():
        for row in obs.astype(np.float32):
            y_ort = sess.run([OUTPUT_NAME], {INPUT_NAME: row[None]})[0]
            y_pt = model(torch.from_numpy(row[None])).numpy()
            worst = max(worst, float(np.abs(y_ort - y_pt).max()))
    return worst


def policy_from_checkpoint(ckpt: dict) -> tuple[Actor, EmpiricalNormalization, float]:
    dims = ckpt["dims"]
    cfg = ckpt["cfg"]
    actor = Actor(
        dims["n_obs"], dims["n_act"], num_envs=1, hidden_dim=cfg["actor_hidden_dim"],
        std_min=cfg["std_min"], std_max=cfg["std_max"],
    )
    sd = {k: v for k, v in ckpt["actor"].items() if k != "noise_scales"}
    actor.load_state_dict(sd, strict=False)
    norm = EmpiricalNormalization(dims["n_obs"])
    norm.load_state_dict(ckpt["obs_normalizer"])
    return actor.eval(), norm.eval(), float(cfg["action_bound"])


def export_checkpoint(
    ckpt_path: str | os.PathLike, onnx_path: str | os.PathLike | None = None, verify: bool = True
) -> tuple[Path, float | None]:
    ckpt_path = Path(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor, norm, bound = policy_from_checkpoint(ckpt)
    if onnx_path is None:
        onnx_path = ckpt_path.with_suffix(".onnx")
    meta = dict(ckpt.get("onnx_metadata") or {})
    meta.update(
        {
            "algorithm": "fasttd3",
            "action_bound": str(bound),
            "task_id": str(ckpt.get("task_id")),
            "checkpoint": str(ckpt.get("global_step")),
            "checkpoint_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
            "run_path": str(ckpt_path),
        }
    )
    out = export_onnx(actor, norm, bound, onnx_path, meta)
    err = None
    if verify:
        rng = np.random.default_rng(0)
        mean = norm._mean.squeeze(0).numpy()
        std = norm._std.squeeze(0).numpy()
        obs = mean + std * rng.standard_normal((64, actor.n_obs)).astype(np.float32)
        err = verify_onnx(out, build_onnx_policy(actor, norm, bound), obs)
    return out, err
