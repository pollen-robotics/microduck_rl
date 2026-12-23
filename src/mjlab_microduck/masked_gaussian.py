import torch
from torch.distributions import Normal, kl_divergence
from rsl_rl.modules.distribution import GaussianDistribution

class _Mask(torch.nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", mask.clone())
    def forward(self, x):
        return x * self.mask

class MaskedGaussian(GaussianDistribution):
    def __init__(self, output_dim, frozen=(), **kw):
        super().__init__(output_dim, **kw)
        mask = torch.ones(output_dim)
        mask[list(frozen)] = 0.0
        self.register_buffer("mask", mask, persistent=False)

    def sample(self): return super().sample() * self.mask
    def deterministic_output(self, out): return out * self.mask
    def as_deterministic_output_module(self): return _Mask(self.mask)  # baked into ONNX
    @property
    def mean(self): return super().mean * self.mask
    @property
    def entropy(self): return (self._distribution.entropy() * self.mask).sum(-1)
    def log_prob(self, a): return (self._distribution.log_prob(a) * self.mask).sum(-1)
    def kl_divergence(self, old, new):
        return (kl_divergence(Normal(*old), Normal(*new)) * self.mask).sum(-1)