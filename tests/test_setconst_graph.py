"""mdp.py Patch 9 (setconst_graph.py): set_const replayed from a CUDA graph.

The graph must compute what eager mjwarp.set_const computes, from the CURRENT
model values on every replay (not the ones present at capture), and must be
dropped when mjlab recaptures its graphs (arrays reallocated).
"""

import mjlab_microduck.tasks  # noqa: F401  (applies the mdp.py patches)
import pytest
import torch

from mjlab_microduck import setconst_graph as sg


def test_patch_applied_and_hashes_match():
    from mjlab.sim.sim import Simulation

    for name, fn in sg._sources().items():
        if name == "Simulation.recompute_constants":
            continue  # patched; its original is checked through the closure below
        assert sg._src_hash(fn) == sg._EXPECTED[name], f"{name} changed upstream"
    assert Simulation.recompute_constants.__module__ == sg.__name__


# Per-world outputs of set_const_fixed / set_const_0 (unbatched ones, e.g.
# actuator_acc0 / stat.meaninertia, are a last-writer race in mujoco_warp).
_FIELDS = ["body_subtreemass", "dof_invweight0", "body_invweight0", "tendon_invweight0", "tendon_length0"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_graph_matches_eager_on_live_inputs():
    import mujoco_warp as mjwarp
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sim.sim import RecomputeLevel
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Velocity-Flat-MicroDuck")
    cfg.scene.num_envs = 64
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    sim = env.sim
    assert sim.use_cuda_graph
    m, d = sim._wp_model, sim._wp_data
    n = sim.num_envs

    def snap():
        wp.synchronize()
        out = {}
        for f in _FIELDS:
            a = getattr(m, f, None)
            if a is not None and a.size and a.shape[0] == n:
                out[f] = wp.to_torch(a).clone()
        out["qpos"] = wp.to_torch(d.qpos).clone()
        return out

    def garbage(level):
        for f in _FIELDS:
            if f == "body_subtreemass" and level.name == "set_const_0":
                continue  # set_const_fixed output, not recomputed by set_const_0
            a = getattr(m, f, None)
            if a is not None and a.size and a.dtype == wp.float32:
                wp.to_torch(a).fill_(123.0)

    mass = wp.to_torch(m.body_mass)
    assert mass.shape[0] == n, "body_mass must be expanded per env (mass DR)"
    gen = torch.Generator(device="cuda:0").manual_seed(0)
    for level in (RecomputeLevel.set_const, RecomputeLevel.set_const_0, RecomputeLevel.set_const):
        # new masses each round: replay must read the live values
        mass.mul_(1 + 0.2 * (torch.rand(mass.shape, device="cuda:0", generator=gen) - 0.5))
        with wp.ScopedDevice(sim.wp_device):
            getattr(mjwarp, level.name)(m, d)
        ref = snap()
        assert len(ref) >= 3
        garbage(level)
        sim.recompute_constants(level)
        got = snap()
        assert level.name in sim.__dict__[sg._ATTR]
        for k in ref:
            torch.testing.assert_close(got[k], ref[k], rtol=1e-5, atol=1e-6, msg=lambda s, k=k: f"{level.name} {k}: {s}")

    sim.create_graph()
    assert sg._ATTR not in sim.__dict__
