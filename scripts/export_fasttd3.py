"""Export a FastTD3 checkpoint to ONNX (normalizer + tanh * action_bound baked in) and verify it.

  uv run scripts/export_fasttd3.py logs/fasttd3/<run>/model_N.pt [--out exports/fasttd3_velocity.onnx]

Output contract = the PPO export (src/mjlab_microduck/export.py): input "obs" [1, 61],
output "actions" [1, 14], opset 18. The checkpoint carries the env's ONNX base metadata
(joint names, default pose, action scale, ...), so no env is built here. Verification runs the
ONNX in onnxruntime on 64 obs drawn around the normalizer's statistics and compares to torch.
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--out", default=None, help="ONNX path (default: next to the checkpoint)")
    p.add_argument("--no-verify", action="store_true")
    p.add_argument("--tol", type=float, default=1e-4, help="max |onnxruntime - torch| accepted")
    a = p.parse_args()

    from mjlab_microduck.fasttd3.export import export_checkpoint

    out, err = export_checkpoint(a.checkpoint, a.out, verify=not a.no_verify)
    print(f"Written {out}")
    if err is not None:
        print(f"onnxruntime vs torch: max |diff| = {err:.3e} (tol {a.tol:g})")
        if err > a.tol:
            print("FAILED numerical check")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
