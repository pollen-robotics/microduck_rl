"""mdp.py Patch 8: remove GPU->CPU syncs from the env step without changing results.

A 4096-env MicroDuck step hit ~166 host syncs (torch sync debug mode). Each one
stalls the Python thread until the GPU queue drains. The causes, and the
replacements (same values, same RNG draws, no sync):

1. ``x[idx] = 0.0`` with a tensor/list index: torch wraps the Python scalar in a
   CPU tensor and copies it to the GPU with a stream sync. Done ~100x per step by
   every manager's reset. -> the scalar becomes a 0-d tensor made on the device
   (``torch.full``, a kernel, no copy).
2. ``x[:, [0, 2]]`` (int list index, e.g. ``asset_cfg.joint_ids`` in rewards):
   the list is copied to the GPU with a sync. -> cached device index tensor.
3. ``CircularBuffer`` (actuator delay + obs history) branched on the GPU
   (``if torch.any(...)`` / ``if torch.all(...)``) on every append / read, i.e.
   per physics substep. -> branchless ``torch.where`` / gather.
4. DR ``_generate_random_values``: ``torch.tensor([lower], device=...)`` copies.
   -> ``torch.full`` with the same dtype.
5. Termination / command episode metrics: ``.item()`` per term per step for the
   log. -> 0-d device tensors; rsl_rl's logger averages them exactly as before.

Functions copied from mjlab are guarded by a source hash: if mjlab changes them,
that piece is skipped (and reported) instead of silently replacing new code.
``MICRODUCK_SYNC_PATCH=0`` disables the whole patch.
"""

from __future__ import annotations

import hashlib
import inspect

import torch

ENV_VAR = "MICRODUCK_SYNC_PATCH"

_SCALAR_TYPES = (bool, int, float)
_orig_setitem = torch.Tensor.__setitem__
_orig_getitem = torch.Tensor.__getitem__
_INDEX_CACHE: dict = {}


# ---------------------------------------------------------------------------
# 1 + 2: Tensor indexing


def _int_list(x) -> bool:
    if type(x) is not list or not x:
        return False
    for e in x:
        if type(e) is not int:  # excludes bool, nested lists, slices, tensors
            return False
    return True


def _dev_list(lst: list, device: torch.device) -> torch.Tensor:
    key = (tuple(lst), device)
    t = _INDEX_CACHE.get(key)
    if t is None:
        t = torch.tensor(lst, dtype=torch.long).to(device)  # one sync, then cached
        _INDEX_CACHE[key] = t
    return t


def _convert_index(idx, device):
    """Int-list components -> cached device tensors. Returns (idx, has_tensor)."""
    if type(idx) is tuple:
        out = None
        has_tensor = False
        for i, e in enumerate(idx):
            if _int_list(e):
                if out is None:
                    out = list(idx)
                out[i] = _dev_list(e, device)
                has_tensor = True
            elif isinstance(e, torch.Tensor):
                has_tensor = True
        return (tuple(out) if out is not None else idx), has_tensor
    if _int_list(idx):
        return _dev_list(idx, device), True
    return idx, isinstance(idx, torch.Tensor)


def setitem_device(self, idx, value):
    """The CUDA path of the patched ``__setitem__`` (device-agnostic, for tests)."""
    idx, has_tensor = _convert_index(idx, self.device)
    if has_tensor and type(value) in _SCALAR_TYPES:
        value = torch.full((), value, dtype=self.dtype, device=self.device)
    return _orig_setitem(self, idx, value)


def getitem_device(self, idx):
    """The CUDA path of the patched ``__getitem__`` (device-agnostic, for tests)."""
    t = type(idx)
    if t is tuple or t is list:
        idx, _ = _convert_index(idx, self.device)
    return _orig_getitem(self, idx)


def _setitem(self, idx, value):
    if self.is_cuda:
        return setitem_device(self, idx, value)
    return _orig_setitem(self, idx, value)


def _getitem(self, idx):
    t = type(idx)
    if (t is tuple or t is list) and self.is_cuda:
        idx, _ = _convert_index(idx, self.device)
    return _orig_getitem(self, idx)


# ---------------------------------------------------------------------------
# 3: CircularBuffer


def _cb_append(self, data: torch.Tensor) -> None:
    if data.shape[0] != self._batch_size:
        raise ValueError(f"Expected batch size {self._batch_size}, got {data.shape[0]}")
    data = data.to(self._device)
    if self._buffer is None:
        self._pointer = -1
        self._buffer = torch.empty(
            (self._max_len, *data.shape), dtype=data.dtype, device=self._device
        )
    self._pointer = (self._pointer + 1) % self._max_len
    self._buffer[self._pointer] = data
    # Backfill the whole history of rows pushed for the first time (was: if torch.any).
    first = (self._num_pushes == 0).view(1, -1, *([1] * (data.ndim - 1)))
    torch.where(first, data.unsqueeze(0), self._buffer, out=self._buffer)
    self._num_pushes += 1


def _cb_getitem(self, key):
    if self._buffer is None:
        raise RuntimeError("Buffer not initialized. Call append() first.")
    if isinstance(key, int):
        key = torch.full((self._batch_size,), key, dtype=torch.long, device=self._device)
    else:
        if key.ndim == 0:
            key = key.expand(self._batch_size)
        key = key.to(device=self._device, dtype=torch.long)
    if key.numel() != self._batch_size:
        raise ValueError(f"Expected {self._batch_size} lags, got {key.numel()}")
    pushes = self._num_pushes.clamp_min(1)
    valid = torch.minimum(key, pushes - 1).clamp_min(0)
    # (was: if torch.all(valid == 0): return self._buffer[self._pointer] -- same
    # values; the gather always returns a copy, as the general branch did.)
    idx = torch.remainder(self._pointer - valid, self._max_len)
    return self._buffer[idx, self._all_indices]


# ---------------------------------------------------------------------------
# 4: DR random values


def _dev_scalar_1d(v, device) -> torch.Tensor:
    """== torch.tensor([v], device=device), built on the device."""
    return torch.full((1,), v, dtype=torch.tensor([v]).dtype, device=device)


def _generate_random_values(distribution, axis_ranges, indexed_data, target_axes, device, operation):
    result = operation.initialize(indexed_data)
    for axis in target_axes:
        lower, upper = axis_ranges[axis]
        lower_bound = _dev_scalar_1d(lower, device)
        upper_bound = _dev_scalar_1d(upper, device)
        if len(indexed_data.shape) > 2:
            shape = (*indexed_data.shape[:-1], 1)
        else:
            shape = indexed_data.shape
        random_vals = distribution.sample(lower_bound, upper_bound, shape, device)
        if len(indexed_data.shape) > 2:
            result[..., axis] = random_vals.squeeze(-1)
        else:
            result = random_vals
    return result


# ---------------------------------------------------------------------------
# 5: episode metrics stay on the device


def _termination_reset(self, env_ids=None):
    if env_ids is None:
        env_ids = slice(None)
    extras = {}
    for key in self._term_dones.keys():
        # (was: int via .item(); the logger turns it into float32 either way)
        extras["Episode_Termination/" + key] = torch.count_nonzero(
            self._term_dones[key][env_ids]
        ).float()
    for term_cfg in self._class_term_cfgs:
        term_cfg.func.reset(env_ids=env_ids)
    return extras


def _command_reset(self, env_ids):
    assert isinstance(env_ids, torch.Tensor)
    extras = {}
    for metric_name, metric_value in self.metrics.items():
        extras[metric_name] = torch.mean(metric_value[env_ids])  # (was: .item())
        metric_value[env_ids] = 0.0
    self.command_counter[env_ids] = 0
    self._resample(env_ids)
    return extras


# ---------------------------------------------------------------------------


def _src_hash(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:12]


# sha256[:12] of the mjlab 1.3.0 source each replacement was copied from.
_EXPECTED = {
    "CircularBuffer.append": "3844e9e22608",
    "CircularBuffer.__getitem__": "67cf3aa49257",
    "_generate_random_values": "c8b5eeb3487c",
    "TerminationManager.reset": "522c908ba0c8",
    "CommandTerm.reset": "eb2fccc9b480",
}


def _targets():
    from mjlab.envs.mdp.dr import _core
    from mjlab.managers.command_manager import CommandTerm
    from mjlab.managers.termination_manager import TerminationManager
    from mjlab.utils.buffers.circular_buffer import CircularBuffer

    return {
        "CircularBuffer.append": (CircularBuffer, "append", _cb_append),
        "CircularBuffer.__getitem__": (CircularBuffer, "__getitem__", _cb_getitem),
        "_generate_random_values": (_core, "_generate_random_values", _generate_random_values),
        "TerminationManager.reset": (TerminationManager, "reset", _termination_reset),
        "CommandTerm.reset": (CommandTerm, "reset", _command_reset),
    }


def apply() -> list[str]:
    """Install the patch. Returns the names of skipped pieces (source changed)."""
    torch.Tensor.__setitem__ = _setitem
    torch.Tensor.__getitem__ = _getitem
    skipped = []
    for name, (owner, attr, new) in _targets().items():
        orig = getattr(owner, attr)
        if getattr(orig, "__module__", None) == __name__:
            continue  # already applied
        if _src_hash(orig) != _EXPECTED[name]:
            skipped.append(name)
            continue
        setattr(owner, attr, new)
    return skipped
