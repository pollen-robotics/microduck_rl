"""Real jump (2026-11-24): hop_flight pays flight, not tumbling or ground contact."""

from types import SimpleNamespace

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_athlete_env_cfg import (
    MICRODUCK_STANDUP_ROBOT_CFG,
    make_microduck_athlete_env_cfg,
)


def _env(n=3):
    term = SimpleNamespace(
        air_t=torch.zeros(n), air_max=torch.zeros(n),
        metrics={"peak_flight_s": torch.zeros(n)},
        active=torch.tensor([True, True, False]),
    )
    sensor = SimpleNamespace(data=SimpleNamespace(found=torch.zeros(n, 1)))
    grav = torch.tensor([[0.0, 0.0, -1.0]] * n)
    robot = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=grav))
    env = SimpleNamespace(
        step_dt=0.02,
        episode_length_buf=torch.full((n,), 100),
        scene={"robot_ground_contact": sensor, "robot": robot},
        command_manager=SimpleNamespace(get_term=lambda _: term),
    )
    return env, term, sensor, robot


def test_flight_is_potential_based_and_capped():
    env, term, sensor, robot = _env()
    total = torch.zeros(3)
    for _ in range(10):  # 0.2 s airborne, cap 0.1 s
        total += microduck_mdp.hop_flight(env, flight_cap_s=0.1)
    assert torch.allclose(total, torch.tensor([1.0, 1.0, 0.0]))  # inactive env: 0
    # Landing and taking off again inside the same window pays nothing more.
    sensor.data.found[:] = 1.0
    assert (microduck_mdp.hop_flight(env, flight_cap_s=0.1) == 0).all()
    sensor.data.found[:] = 0.0
    assert (microduck_mdp.hop_flight(env, flight_cap_s=0.1) == 0).all()


def test_touching_or_tumbling_is_not_flight():
    env, term, sensor, robot = _env()
    sensor.data.found[0] = 1.0  # env 0 touching
    robot.data.projected_gravity_b[1] = torch.tensor([0.0, -1.0, 0.0])  # env 1 on its side
    r = microduck_mdp.hop_flight(env)
    assert (r == 0).all() and (term.air_t == 0).all()


def test_athlete_trains_on_groundcontact_with_jump_terms():
    cfg = make_microduck_athlete_env_cfg()
    assert cfg.scene.entities["robot"] is MICRODUCK_STANDUP_ROBOT_CFG
    names = {s.name for s in cfg.scene.sensors}
    assert {"robot_ground_contact", "nonfoot_ground_contact", "feet_ground_contact"} <= names
    assert cfg.rewards["hop_flight"].weight > 0
    assert cfg.rewards["nonfoot_ground_contact"].weight < 0  # cost >= 0


def test_reset_spawn_drop_is_not_flight():
    env, term, sensor, robot = _env()
    env.episode_length_buf = torch.zeros(3, dtype=torch.long)  # just reset
    assert (microduck_mdp.hop_flight(env) == 0).all()
