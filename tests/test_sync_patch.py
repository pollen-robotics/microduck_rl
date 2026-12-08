"""mdp.py Patch 8 (sync_patch.py): every replacement is bit-identical to mjlab's.

Patch 8 removes GPU->CPU syncs from the env step. It may only change WHEN the
host waits, never a value or an RNG draw. Each piece is compared with the
original on the same inputs; CPU always, CUDA too when available.
"""

import random

import mjlab_microduck.tasks  # noqa: F401  (applies the mdp.py patches)
import pytest
import torch
from mjlab.envs.mdp.dr import _core
from mjlab.envs.mdp.dr._types import resolve_distribution
from mjlab.utils.buffers.circular_buffer import CircularBuffer

from mjlab_microduck import sync_patch as sp

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _orig(name):
    """The pre-patch mjlab function: re-execute its module from source."""
    import importlib.util
    import types

    owner, attr, _ = sp._targets()[name]
    mod_name = owner.__name__ if isinstance(owner, types.ModuleType) else owner.__module__
    fresh = importlib.util.module_from_spec(importlib.util.find_spec(mod_name))
    fresh.__spec__.loader.exec_module(fresh)
    obj = fresh if isinstance(owner, types.ModuleType) else getattr(fresh, owner.__name__)
    return getattr(obj, attr)


def test_patch_applied_and_hashes_match():
    """mjlab 1.3.0 sources == the ones copied; all pieces installed."""
    for name, (owner, attr, new) in sp._targets().items():
        assert getattr(owner, attr) is new, f"{name} not patched (mjlab source changed?)"
        assert sp._src_hash(_orig(name)) == sp._EXPECTED[name]
    assert torch.Tensor.__setitem__ is sp._setitem
    assert torch.Tensor.__getitem__ is sp._getitem


# --- indexing ---------------------------------------------------------------

_INDICES = [
    lambda d: torch.tensor([0, 3, 5], device=d),
    lambda d: torch.tensor([5, 0], device=d),
    lambda d: torch.rand(7, generator=torch.Generator().manual_seed(1)).to(d) < 0.5,
    lambda d: [1, 4],
    lambda d: (slice(None), [0, 2]),
    lambda d: (torch.tensor([1, 2], device=d), 1),
    lambda d: (torch.tensor([1, 2], device=d), [0, 2]),
    lambda d: (slice(1, 4), torch.tensor([2], device=d)),
    lambda d: 3,
    lambda d: (slice(None), 1),
    lambda d: (Ellipsis, [2]),
]
_VALUES = [0.0, 1.7, -3, True, False, 2]
_DTYPES = [torch.float32, torch.float64, torch.int64, torch.int32, torch.bool]


@pytest.mark.parametrize("device", DEVICES)
def test_setitem_identical(device):
    for mk in _INDICES:
        for value in _VALUES:
            for dtype in _DTYPES:
                base = (torch.arange(21, device=device).reshape(7, 3) % 4).to(dtype)
                a, b = base.clone(), base.clone()
                idx = mk(device)
                try:
                    sp._orig_setitem(a, idx, value)
                except Exception as e:  # the patch must fail the same way
                    with pytest.raises(type(e)):
                        sp.setitem_device(b, idx, value)
                    continue
                sp.setitem_device(b, idx, value)
                assert a.dtype == b.dtype and torch.equal(a, b), (idx, value, dtype)


@pytest.mark.parametrize("device", DEVICES)
def test_getitem_identical(device):
    x = torch.randn(7, 3, generator=torch.Generator().manual_seed(0)).to(device)
    for mk in _INDICES:
        idx = mk(device)
        assert torch.equal(sp._orig_getitem(x, idx), sp.getitem_device(x, idx)), idx
    # an int-list read is a copy, as before (writing to it must not touch x)
    y = sp.getitem_device(x, (slice(None), [0, 2]))
    y += 1
    assert torch.equal(sp._orig_getitem(x, (slice(None), [0, 2])) + 1, y)


# --- CircularBuffer -----------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_len", [1, 2, 4, 7])
@pytest.mark.parametrize("feat", [(), (3,), (2, 5)])
def test_circular_buffer_identical(device, max_len, feat):
    orig_append, orig_get = _orig("CircularBuffer.append"), _orig("CircularBuffer.__getitem__")
    B = 6
    rng = random.Random(max_len * 31 + len(feat))
    g = torch.Generator().manual_seed(rng.randrange(1 << 30))
    a = CircularBuffer(max_len=max_len, batch_size=B, device=device)
    b = CircularBuffer(max_len=max_len, batch_size=B, device=device)
    for _ in range(120):
        op = rng.random()
        if op < 0.15:
            ids = None if rng.random() < 0.2 else torch.tensor(
                rng.sample(range(B), rng.randint(1, B)), device=device)
            a.reset(ids)
            b.reset(None if ids is None else ids.clone())
        else:
            data = torch.randn(B, *feat, generator=g).to(device)
            orig_append(a, data)
            sp._cb_append(b, data)
        if a._buffer is None:
            continue
        assert torch.equal(a._buffer, b._buffer) and torch.equal(a._num_pushes, b._num_pushes)
        for key in (0, rng.randrange(max_len + 2),
                    torch.randint(0, max_len + 2, (B,), generator=g).to(device),
                    torch.zeros(B, dtype=torch.long, device=device),
                    torch.tensor(rng.randrange(max_len), device=device)):
            assert torch.equal(orig_get(a, key), sp._cb_getitem(b, key))


# --- DR random values ---------------------------------------------------------


class _Op:
    def __init__(self, kind):
        self.kind = kind

    def initialize(self, x):
        return x.clone() if self.kind == "abs" else torch.zeros_like(x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dist", ["uniform", "log_uniform", "gaussian"])
def test_generate_random_values_identical(device, dist):
    orig = _orig("_generate_random_values")
    for shape, axes, ranges in (
        ((5, 4), [0], {0: (0.8, 1.2)}),
        ((5, 2, 3), [0, 2], {0: (0.1, 0.5), 2: (-0.02, 0.03)}),
        *([((5, 2, 3), [1], {1: (1, 3)})] if dist == "uniform" else []),  # int64 bounds
    ):
        data = torch.rand(*shape, generator=torch.Generator().manual_seed(3)).to(device)
        for kind in ("abs", "scale"):
            torch.manual_seed(11)
            r1 = orig(resolve_distribution(dist), ranges, data, axes, device, _Op(kind))
            torch.manual_seed(11)
            r2 = sp._generate_random_values(resolve_distribution(dist), ranges, data, axes, device, _Op(kind))
            torch.testing.assert_close(r2, r1, rtol=0, atol=0, equal_nan=True)  # dtype too


def test_dev_scalar_matches_torch_tensor():
    import numpy as np

    for v in (0.3, 2, True, np.float64(0.1), np.float32(0.2), np.int32(4)):
        t = torch.tensor([v])
        assert torch.equal(sp._dev_scalar_1d(v, "cpu"), t) and sp._dev_scalar_1d(v, "cpu").dtype == t.dtype


# --- episode metrics ------------------------------------------------------------


def test_metric_tensors_log_like_item():
    """rsl_rl's logger: non-tensor v -> torch.Tensor([v]) (float32). The 0-d
    tensors the patch logs instead must give the same float32."""
    done = torch.rand(4096, generator=torch.Generator().manual_seed(0)) < 0.3
    ids = torch.arange(0, 4096, 3)
    old = torch.Tensor([torch.count_nonzero(done[ids]).item()])
    new = torch.count_nonzero(done[ids]).float().unsqueeze(0)
    assert old.dtype == new.dtype and torch.equal(old, new)
    m = torch.rand(4096, generator=torch.Generator().manual_seed(1))
    old = torch.Tensor([torch.mean(m[ids]).item()])
    new = torch.mean(m[ids]).unsqueeze(0)
    assert torch.equal(old, new)
