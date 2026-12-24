"""Exercise the train hook before mjlab or any checkpoint is loaded."""

import os
import sys

import pytest

from mjlab_microduck import checkpoints, train_hook


@pytest.mark.parametrize("args", [
    ["--init-checkpoint"],
    ["--init-checkpoint="],
    ["--init-checkpoint", ""],
    ["--init-checkpoint", "--agent.max-iterations", "5"],
])
def test_missing_checkpoint_value_preserves_args_and_env(monkeypatch, args):
    argv = ["train", "Task", *args]
    monkeypatch.setattr(sys, "argv", argv.copy())
    monkeypatch.setenv(checkpoints.INIT_CHECKPOINT_ENV, "previous.pt")
    monkeypatch.setattr(checkpoints, "install_init_checkpoint_patch", lambda: pytest.fail("unexpected load"))

    with pytest.raises(SystemExit, match="--init-checkpoint needs a value"):
        train_hook.maybe_init_checkpoint()
    assert sys.argv == argv
    assert os.environ[checkpoints.INIT_CHECKPOINT_ENV] == "previous.pt"


def test_explicit_checkpoint_value_can_look_like_an_option(monkeypatch):
    monkeypatch.delenv(checkpoints.INIT_CHECKPOINT_ENV, raising=False)
    args = ["Task", "--init-checkpoint=--name.pt", "--agent.max-iterations", "5"]
    assert checkpoints.consume_init_flag(args) == ["Task", "--agent.max-iterations", "5"]
    assert os.environ[checkpoints.INIT_CHECKPOINT_ENV] == "--name.pt"
