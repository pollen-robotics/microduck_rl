"""CPU tests for the FastTD3 trainer pieces (no env, no GPU).

C51 projection, n-step returns with terminations vs truncations, the replay buffer's next-obs /
terminal-obs / NaN-mask logic, and the ONNX export contract + numerical match.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mjlab_microduck.fasttd3.networks import Actor, Critic, project_distribution
from mjlab_microduck.fasttd3.replay import NStepReplayBuffer, nstep_return

GAMMA = 0.99


# ------------------------------------------------------------------------------------------ C51
def _support(v_min=-10.0, v_max=10.0, n=51):
    return torch.linspace(v_min, v_max, n)


def test_projection_conserves_mass_and_mean():
    torch.manual_seed(0)
    z = _support()
    B = 512
    probs = torch.softmax(torch.randn(B, z.numel()) * 2, dim=-1)
    r = torch.randn(B) * 0.5
    boot = (torch.rand(B) > 0.3).float()
    disc = GAMMA ** torch.randint(1, 9, (B,)).float()
    proj = project_distribution(probs, r, boot, disc, z)
    assert proj.shape == probs.shape
    assert torch.all(proj >= -1e-7)
    torch.testing.assert_close(proj.sum(-1), torch.ones(B), atol=1e-5, rtol=0)
    # Linear interpolation onto the support preserves the mean when nothing is clipped.
    exp_mean = r + boot * disc * (probs * z).sum(-1)
    inside = ((r.unsqueeze(1) + (boot * disc).unsqueeze(1) * z) .abs() <= 10.0).all(-1)
    torch.testing.assert_close((proj * z).sum(-1)[inside], exp_mean[inside], atol=1e-4, rtol=0)


def test_projection_terminal_is_point_mass_on_reward():
    z = _support()  # delta_z = 0.4
    probs = torch.softmax(torch.randn(3, z.numel()), -1)
    r = torch.tensor([0.0, 0.2, 1.2])  # on-atom, between atoms, on-atom
    proj = project_distribution(probs, r, torch.zeros(3), torch.ones(3), z)
    torch.testing.assert_close(proj.sum(-1), torch.ones(3))
    torch.testing.assert_close((proj * z).sum(-1), r, atol=1e-5, rtol=0)
    i0 = int(torch.argmin((z - 0.0).abs()))
    assert proj[0, i0] == pytest.approx(1.0, abs=1e-6)  # exact atom keeps its mass (l == u fix)
    j = int(torch.argmin((z - 0.0).abs()))
    assert proj[1, j] == pytest.approx(0.5, abs=1e-5) and proj[1, j + 1] == pytest.approx(0.5, abs=1e-5)


def test_projection_clips_to_support_edges():
    z = _support()
    probs = torch.softmax(torch.zeros(2, z.numel()), -1)
    proj = project_distribution(probs, torch.tensor([100.0, -100.0]), torch.ones(2), torch.ones(2), z)
    assert proj[0, -1] == pytest.approx(1.0, abs=1e-6)
    assert proj[1, 0] == pytest.approx(1.0, abs=1e-6)


def test_critic_cdq_target_picks_lower_mean():
    torch.manual_seed(1)
    c = Critic(5, 2, num_atoms=21, v_min=-5, v_max=5, hidden_dim=32)
    p1, p2, v = c.target_distribution(torch.randn(16, 5), torch.rand(16, 2) * 2 - 1,
                                      torch.zeros(16), torch.ones(16), torch.full((16,), GAMMA))
    assert torch.equal(p1, p2)
    torch.testing.assert_close(c.get_value(p1), v)


# -------------------------------------------------------------------------------------- n-step
def test_nstep_no_end():
    r = torch.tensor([[1.0, 2.0, 3.0]])
    f = torch.zeros(1, 3, dtype=torch.bool)
    o = nstep_return(r, f, f, GAMMA)
    assert o["returns"].item() == pytest.approx(1 + 2 * GAMMA + 3 * GAMMA**2)
    assert o["n_eff"].item() == 3 and o["bootstrap"].item() == 1.0
    assert o["discount"].item() == pytest.approx(GAMMA**3)
    assert not o["truncated"].item()


def test_nstep_termination_stops_and_kills_bootstrap():
    r = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    ended = torch.tensor([[False, True, False, False]])
    o = nstep_return(r, ended, ended.clone(), GAMMA)
    assert o["returns"].item() == pytest.approx(1 + 2 * GAMMA)  # reward of the terminal step included, later ones not
    assert o["n_eff"].item() == 2 and o["bootstrap"].item() == 0.0
    assert not o["truncated"].item()


def test_nstep_truncation_stops_but_bootstraps():
    r = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    ended = torch.tensor([[False, False, True, False]])
    term = torch.zeros_like(ended)
    o = nstep_return(r, ended, term, GAMMA)
    assert o["returns"].item() == pytest.approx(1 + 2 * GAMMA + 3 * GAMMA**2)
    assert o["n_eff"].item() == 3 and o["bootstrap"].item() == 1.0
    assert o["discount"].item() == pytest.approx(GAMMA**3)
    assert o["truncated"].item()


def test_nstep_terminated_and_timed_out_same_step_does_not_bootstrap():
    ended = torch.tensor([[True, False]])
    o = nstep_return(torch.tensor([[5.0, 1.0]]), ended, ended.clone(), GAMMA)
    assert o["bootstrap"].item() == 0.0 and o["returns"].item() == pytest.approx(5.0)


# -------------------------------------------------------------------------------------- buffer
def _scripted_buffer(store_terminal_obs=True, n_steps=3, capacity=64):
    """1 env. obs at step t = [t]; time-out after t=4 (terminal obs = 1000+t), termination after t=9.
    After each end the next obs is the reset obs = [-(t+1)] so we can tell the sources apart."""
    buf = NStepReplayBuffer(1, capacity, 1, 2, 1, n_steps, GAMMA, "cpu",
                            store_terminal_obs=store_terminal_obs, max_episode_length=5)
    for t in range(20):
        obs = torch.tensor([[float(t)]])
        timeout, term = t == 4, t == 9
        ended = torch.tensor([timeout or term])
        terminal = torch.tensor([[1000.0 + t]])
        buf.add(obs, obs.repeat(1, 2), torch.zeros(1, 1), torch.tensor([1.0]), torch.tensor([term]), ended,
                torch.tensor([True]), terminal, terminal.repeat(1, 2))
    return buf


def test_buffer_next_obs_sources():
    torch.manual_seed(0)
    buf = _scripted_buffer()
    b = buf.sample(4096)
    obs, nxt, boot, n_eff = b["obs"][:, 0], b["next_obs"][:, 0], b["bootstrap"], b["n_eff"]
    assert torch.all(b["weight"] == 1)
    for o, nx, bt, ne in zip(obs.tolist(), nxt.tolist(), boot.tolist(), n_eff.tolist()):
        t = int(o)
        if t <= 4 and t + ne - 1 == 4:  # window hit the time-out: true terminal obs, bootstrapped
            assert nx == 1004.0 and bt == 1.0
        elif t <= 9 and t + ne - 1 == 9:  # window hit the termination: no bootstrap
            assert bt == 0.0
        else:
            assert ne == 3 and nx == t + 3 and bt == 1.0
    # the head is never crossed: obs[t+n] must exist (ptr=20 -> starts <= 16)
    assert obs.max().item() <= 16


def test_buffer_reset_obs_mode_matches_reference_approximation():
    torch.manual_seed(0)
    buf = _scripted_buffer(store_terminal_obs=False)
    b = buf.sample(2048)
    hit_timeout = (b["obs"][:, 0] <= 4) & (b["obs"][:, 0] + b["n_eff"] - 1 == 4)
    assert hit_timeout.any()
    assert torch.all(b["next_obs"][hit_timeout, 0] == 5.0)  # obs stored at t=5 (post-reset stand-in)
    assert torch.all(b["bootstrap"][hit_timeout] == 1.0)


def test_buffer_rewards_and_discount_from_window():
    torch.manual_seed(0)
    buf = _scripted_buffer()
    b = buf.sample(512)
    for ne, ret, disc in zip(b["n_eff"].tolist(), b["rewards"].tolist(), b["discount"].tolist()):
        assert ret == pytest.approx(sum(GAMMA**k for k in range(ne)), rel=1e-6)
        assert disc == pytest.approx(GAMMA**ne, rel=1e-6)


def test_buffer_invalid_transitions_get_zero_weight():
    torch.manual_seed(0)
    buf = NStepReplayBuffer(1, 64, 1, 1, 1, 2, GAMMA, "cpu", max_episode_length=100)
    for t in range(30):
        buf.add(torch.tensor([[float(t)]]), torch.tensor([[float(t)]]), torch.zeros(1, 1), torch.tensor([1.0]),
                torch.tensor([False]), torch.tensor([False]), torch.tensor([t != 10]))
    b = buf.sample(4096)
    o = b["obs"][:, 0]
    touches = (o == 10) | (o == 9) | (o == 8)  # windows [t, t+1] or next obs at slot 10
    assert torch.all(b["weight"][touches] == 0)
    assert torch.all(b["weight"][~touches] == 1)


def test_buffer_wraparound_stays_consistent():
    torch.manual_seed(0)
    buf = NStepReplayBuffer(2, 16, 1, 1, 1, 4, GAMMA, "cpu", max_episode_length=100)
    for t in range(100):
        o = torch.tensor([[float(t)], [float(-t)]])
        buf.add(o, o, torch.zeros(2, 1), torch.ones(2), torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
    b = buf.sample(1000)
    o, nx = b["obs"][:, 0], b["next_obs"][:, 0]
    pos = o >= 0
    assert torch.all(nx[pos] == o[pos] + 4) and torch.all(nx[~pos] == o[~pos] - 4)
    assert o[pos].min() >= 100 - 16 and o[pos].max() <= 100 - 5


# --------------------------------------------------------------------------------------- actor
def test_actor_noise_resampled_only_for_done_envs():
    torch.manual_seed(0)
    a = Actor(4, 3, num_envs=6, hidden_dim=32, std_min=0.1, std_max=0.4)
    before = a.noise_scales.clone()
    assert torch.all((before >= 0.1) & (before <= 0.4))
    dones = torch.tensor([1, 0, 0, 1, 0, 0])
    a.explore(torch.zeros(6, 4), dones)
    keep = dones == 0
    assert torch.equal(a.noise_scales[keep], before[keep])
    assert not torch.equal(a.noise_scales[~keep], before[~keep])


# ---------------------------------------------------------------------------------------- ONNX
def _trained_like_policy(n_obs=61, n_act=14):
    from rsl_rl.modules import EmpiricalNormalization

    torch.manual_seed(0)
    actor = Actor(n_obs, n_act, num_envs=1, hidden_dim=512, init_scale=1.0)  # big head -> saturating outputs
    norm = EmpiricalNormalization(n_obs).train()
    norm.update(torch.randn(4096, n_obs) * torch.linspace(0.1, 5, n_obs) + torch.linspace(-2, 2, n_obs))
    return actor.eval(), norm.eval()


def test_onnx_export_contract_and_numerical_match(tmp_path):
    import onnx
    import onnxruntime as ort

    from mjlab_microduck.fasttd3.export import build_onnx_policy, export_onnx, verify_onnx

    actor, norm = _trained_like_policy()
    bound = 1.5
    path = export_onnx(actor, norm, bound, tmp_path / "p.onnx", {"algorithm": "fasttd3"})
    m = onnx.load(str(path))
    assert m.opset_import[0].version == 18
    assert {p.key: p.value for p in m.metadata_props}["algorithm"] == "fasttd3"
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (inp,), (out,) = sess.get_inputs(), sess.get_outputs()
    assert inp.name == "obs" and list(inp.shape) == [1, 61]
    assert out.name == "actions" and list(out.shape) == [1, 14]

    rng = np.random.default_rng(0)
    obs = (norm._mean.numpy() + norm._std.numpy() * rng.standard_normal((128, 61))).astype(np.float32)
    err = verify_onnx(path, build_onnx_policy(actor, norm, bound), obs)
    assert err < 1e-5
    # Independent reference: normalizer + actor + tanh * bound, computed by hand.
    x = torch.from_numpy(obs[:1])
    expect = actor((x - norm._mean) / (norm._std + norm.eps)) * bound
    got = sess.run(["actions"], {"obs": obs[:1]})[0]
    np.testing.assert_allclose(got, expect.detach().numpy(), atol=1e-5)
    assert np.abs(got).max() <= bound + 1e-6


def test_export_checkpoint_roundtrip(tmp_path):
    from dataclasses import asdict

    from mjlab_microduck.fasttd3.config import FastTD3Config
    from mjlab_microduck.fasttd3.export import export_checkpoint

    actor, norm = _trained_like_policy()
    cfg = FastTD3Config(action_bound=1.2)
    ck = {"cfg": asdict(cfg), "dims": {"n_obs": 61, "n_critic_obs": 80, "n_act": 14},
          "actor": actor.state_dict(), "obs_normalizer": norm.state_dict(), "task_id": "X",
          "global_step": 7, "onnx_metadata": {"joint_names": ["a", "b"]}}
    p = tmp_path / "model_7.pt"
    torch.save(ck, p)
    out, err = export_checkpoint(p)
    assert out.exists() and err is not None and err < 1e-5
    import onnx

    meta = {q.key: q.value for q in onnx.load(str(out)).metadata_props}
    assert meta["action_bound"] == "1.2" and meta["checkpoint"] == "7" and meta["joint_names"] == "a,b"
    assert not math.isnan(float(meta["action_bound"]))
