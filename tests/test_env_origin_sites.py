"""mdp.py Patch 7: no per-env `env_origin_<i>` sites in the compiled model.

mjlab's TerrainEntity adds one visual-only site per env to the shared worldbody;
MuJoCo Warp then computes num_envs + 7 sites in every world (O(num_envs^2)): at
4096 envs `_site_local_to_global` was 37 % of GPU time. CPU only, no simulation.
"""

import mjlab_microduck.tasks  # noqa: F401  (registers tasks, applies the mdp.py patches)
import mujoco
import pytest
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg


@pytest.mark.parametrize("task", ["Mjlab-Velocity-Flat-MicroDuck", "Mjlab-Velocity-Rough-MicroDuck"])
def test_site_count_does_not_scale_with_num_envs(task):
    nsite = {}
    for n in (1, 64):
        cfg = load_env_cfg(task)
        cfg.scene.num_envs = n
        m = Scene(cfg.scene, device="cpu").compile()
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i) or "" for i in range(m.nsite)]
        assert not [s for s in names if s.startswith("env_origin")]
        nsite[n] = m.nsite
    assert nsite[1] == nsite[64]
