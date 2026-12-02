"""One CUDA co-existence probe per process: python cuda_diag.py <order> where
order is "torch", "warp", "warp,torch" or "torch,warp". Exit 0 = all worked."""
import sys

for lib in sys.argv[1].split(","):
    if lib == "torch":
        import torch
        x = torch.ones(4, device="cuda") * 2
        print("torch ok", torch.version.cuda, float(x.sum()), flush=True)
    elif lib == "warp":
        import warp as wp
        wp.config.quiet = True
        wp.init()
        a = wp.zeros(4, dtype=float, device="cuda:0")
        print("warp ok", wp.config.version, a.device, flush=True)
