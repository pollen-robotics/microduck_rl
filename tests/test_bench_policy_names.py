"""Same-named exports from separate runs must keep their own scores."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("script", ["kick_bench", "sitstand_bench", "velstand_bench"])
def test_same_policy_filename(script, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    bench = importlib.import_module(script)
    assert bench.policy_names(["a.onnx", "other/b.onnx"]) == ["a", "b"]
    paths = ["first/policy.onnx", "second/policy.onnx"]
    scores = {paths[0]: 12.0, paths[1]: 34.0}
    monkeypatch.setattr(bench, "OnnxMLP", lambda path, device: scores[path])
    monkeypatch.setattr(bench, "build_env", lambda *args: None)
    if script == "velstand_bench":
        options = ["--only", "push"]
        monkeypatch.setattr(bench, "Bench", lambda env: SimpleNamespace())
        monkeypatch.setattr(bench, "run_push", lambda env, score, k: {
            "case": {"fell": score, "rec_of_fell": 0, "up_at_end": 0}
        })
    else:
        options = ["--foot", "left"] if script == "kick_bench" else ["--only", "sit"]
        monkeypatch.setattr(bench, "run", lambda env, score, *args: {"case": score})
    monkeypatch.setattr(sys, "argv", [script, *paths, *options, "--device", "cpu"])
    bench.main()
    table = [line.split("|") for line in capsys.readouterr().out.splitlines() if line.startswith("|")]
    assert "12" in table[-1][2]
    assert "34" in table[-1][3]
    assert table[0][2].strip() != table[0][3].strip()
