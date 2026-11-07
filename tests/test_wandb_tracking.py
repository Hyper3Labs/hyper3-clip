import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from hyper3_clip import wandb_tracking


@pytest.fixture(autouse=True)
def isolated_tracking(monkeypatch, tmp_path):
    for key in ("WANDB_API_KEY", "WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_MODE", "WANDB_PROJECT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("HYPER3CLIP_WANDB_ENV_FILE", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").touch()
    monkeypatch.setattr(wandb_tracking, "_REPO_ROOT", repo)


@pytest.fixture
def sdk(monkeypatch):
    sdk = SimpleNamespace(calls=[], finished=False)

    @contextmanager
    def init(**options):
        sdk.calls.append(options)
        try:
            yield sdk
        finally:
            sdk.finished = True

    sdk.init = init
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    return sdk


@pytest.mark.parametrize("endpoint", [None, "https://wandb.test"])
def test_file_key_and_routing_override_ambient_route(monkeypatch, sdk, tmp_path, endpoint):
    (tmp_path / ".env").write_text(
        'export WANDB_API_KEY="test-file-key"\nWANDB_ENTITY=file-team\nWANDB_PROJECT=file-project\n'
        + (f"WANDB_BASE_URL={endpoint}\n" if endpoint else ""),
        encoding="utf-8",
    )
    monkeypatch.setenv("WANDB_API_KEY", "test-ambient-key")
    monkeypatch.setenv("WANDB_BASE_URL", "https://stale.test")
    monkeypatch.setenv("WANDB_ENTITY", "stale-team")
    monkeypatch.setenv("WANDB_PROJECT", "stale-project")
    config = {"batch_size": 16}
    output = tmp_path / "output"

    with wandb_tracking.experiment_run(job_type="train", name="run", output_dir=output, config=config) as run:
        assert run is sdk
        assert not sdk.finished

    assert sdk.finished
    options = sdk.calls[0]
    assert options["settings"]["api_key"] == "test-file-key"
    assert options["settings"]["base_url"] == (endpoint or "https://api.wandb.ai")
    assert options["entity"] == "file-team"
    assert options["project"] == "file-project"
    assert options["config"] == {"batch_size": 16}
    assert options["dir"] == str(output)
    assert output.is_dir()


def test_disabled_mode_skips_sdk_and_env_file(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("HYPER3CLIP_WANDB_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setitem(sys.modules, "wandb", None)

    with wandb_tracking.experiment_run(job_type="eval", name="run", output_dir=tmp_path, config={}) as run:
        assert run is None


def test_unconfigured_run_skips_sdk(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "wandb", None)

    with wandb_tracking.experiment_run(job_type="eval", name="run", output_dir=tmp_path, config={}) as run:
        assert run is None


def test_explicit_online_mode_requires_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setitem(sys.modules, "wandb", None)

    with (
        pytest.raises(ValueError, match="WANDB_API_KEY"),
        wandb_tracking.experiment_run(job_type="eval", name="run", output_dir=tmp_path, config={}),
    ):
        pass


def test_explicit_offline_mode_uses_file_routing_without_credentials(monkeypatch, sdk, tmp_path):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_BASE_URL", "https://stale.test")
    monkeypatch.setenv("WANDB_PROJECT", "stale-project")
    (tmp_path / ".env").write_text("WANDB_ENTITY=file-team\nWANDB_PROJECT=file-project\n", encoding="utf-8")

    with wandb_tracking.experiment_run(job_type="eval", name="run", output_dir=tmp_path, config={}) as run:
        assert run is sdk

    assert sdk.calls[0]["mode"] == "offline"
    assert sdk.calls[0]["project"] == "file-project"
    assert sdk.calls[0]["entity"] == "file-team"
    assert sdk.calls[0]["settings"]["base_url"] == "https://api.wandb.ai"
    assert "api_key" not in sdk.calls[0]["settings"]
