from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from scripts import evaluate

from hyper3_clip.evaluation import runner


@pytest.fixture
def tracked_eval(monkeypatch, tmp_path):
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "name: smoke\ntasks:\n  - {id: fixture/cifar, name: imagefolder_zero_shot}\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--checkpoint",
            "org/checkpoint",
            "--suite",
            str(suite),
            "--output-dir",
            str(output_dir),
            "--model-id",
            "fixture",
            "--model-group",
            "comparison",
            "--device",
            "cpu",
            "--precision",
            "bf16",
        ],
    )
    monkeypatch.setattr(
        runner.Hyper3CLIP, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(eval=lambda: None)
    )
    monkeypatch.setattr(runner, "_tokenizer_for", lambda model: None)
    runs = []

    @contextmanager
    def capture_run(**kwargs):
        logged = {}
        runs.append((kwargs, logged))
        yield SimpleNamespace(log=logged.update)

    monkeypatch.setattr(evaluate, "experiment_run", capture_run)
    return suite, output_dir, runs


def test_cli_logs_fresh_and_cached_task_metrics(monkeypatch, tracked_eval, capsys):
    _, output_dir, runs = tracked_eval
    evaluations = []

    def fake_evaluate(self, model, tokenizer, task):
        evaluations.append(task.id)
        return {"accuracy": 0.75, "num_images": 12, "label": "cifar", "valid": True}

    monkeypatch.setattr(runner.EvalRunner, "_evaluate", fake_evaluate)

    assert evaluate.main() == 0
    record_path = output_dir / "fixture" / "fixture_cifar.json"
    assert capsys.readouterr().out.splitlines()[-1] == str(record_path)
    record = json.loads(record_path.read_text(encoding="utf-8"))

    assert evaluate.main() == 0
    assert capsys.readouterr().out.splitlines() == ["cache_hit: fixture.fixture/cifar", str(record_path)]
    assert evaluations == ["fixture/cifar"]
    assert len(runs) == 2
    for metadata, logged in runs:
        assert metadata["job_type"] == "evaluation"
        assert metadata["group"] == "comparison"
        assert metadata["config"]["checkpoint"] == "org/checkpoint"
        assert metadata["config"]["model_id"] == "fixture"
        assert metadata["config"]["suite"] == "smoke"
        assert metadata["config"]["tasks"] == ["fixture/cifar"]
        assert metadata["config"]["precision"] == "bf16"
        assert logged == {
            "eval/fixture/cifar/accuracy": 0.75,
            "eval/fixture/cifar/num_images": 12,
            "eval/fixture/cifar/elapsed_seconds": record["elapsed_seconds"],
        }


def test_cli_logs_completed_task_before_later_failure(monkeypatch, tracked_eval):
    suite, output_dir, runs = tracked_eval
    with suite.open("a", encoding="utf-8") as handle:
        handle.write("  - {id: broken, name: imagefolder_zero_shot}\n")

    def fake_evaluate(self, model, tokenizer, task):
        if task.id == "broken":
            raise RuntimeError("dataset unavailable")
        return {"accuracy": 0.75}

    monkeypatch.setattr(runner.EvalRunner, "_evaluate", fake_evaluate)

    with pytest.raises(RuntimeError, match="dataset unavailable"):
        evaluate.main()

    assert (output_dir / "fixture" / "fixture_cifar.json").is_file()
    assert runs[0][1]["eval/fixture/cifar/accuracy"] == 0.75
