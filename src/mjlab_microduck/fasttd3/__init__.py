"""FastTD3 (Seo et al. 2025) for mjlab tasks — an off-policy alternative to the PPO path.

Reference implementation: github.com/younggyoseo/FastTD3 (fast_td3/{fast_td3,fast_td3_utils,train,
hyperparams}.py). This package keeps its algorithm (distributional C51 critic, clipped double-Q,
n-step returns, per-env exploration std, delayed actor, soft targets, empirical obs normalization)
and adapts the plumbing to this repo's contract: 61D "actor" obs group, asymmetric "critic" group,
14D joint-position actions, normalizer baked into the ONNX (same `obs`/`actions` names, opset 18).

Entry points: `scripts/train_fasttd3.py` (train) and `scripts/export_fasttd3.py` (checkpoint -> ONNX).
"""

from mjlab_microduck.fasttd3.config import FastTD3Config  # noqa: F401
