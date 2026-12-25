"""Exercise the run summary without accessing W&B."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace


def summary(files):
    path = Path(__file__).resolve().parents[1] / "scripts" / "wandb_utils.py"
    spec = importlib.util.spec_from_file_location("wandb_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run = SimpleNamespace(
        name="example", id="run", state="finished", created_at="2026-01-01T12:00:00Z",
        metadata={"args": ["task"]}, summary={}, config={},
        files=lambda: [SimpleNamespace(name=name) for name in files],
    )
    return module.print_run_info(run)


def test_checkpoints_sorted_by_iteration(capsys):
    info = summary(["model_9.pt", "model_100.pt", "model_final.pt", "model_10.pt", "model_0.pt"])
    assert info["checkpoints"] == ["model_0.pt", "model_9.pt", "model_10.pt", "model_100.pt"]
    assert "Last ckpt:    model_100.pt" in capsys.readouterr().out


def test_no_numbered_checkpoints(capsys):
    assert summary(["model_backup.pt", "metadata.json"])["checkpoints"] == []
    assert "Last ckpt:    none" in capsys.readouterr().out
