"""Optional Weights & Biases run lifecycle for the experiment scripts."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wandb.sdk.wandb_run import Run

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CLOUD_API = "https://api.wandb.ai"
_INSTALL_HINT = "Install the W&B extra with `pip install -e '.[wandb]'`."
_ROUTE_KEYS = ("WANDB_API_KEY", "WANDB_BASE_URL", "WANDB_ENTITY", "WANDB_PROJECT")


def _dotenv_settings() -> dict[str, str]:
    if override := os.environ.get("HYPER3CLIP_WANDB_ENV_FILE"):
        path = Path(override).expanduser()
        if not path.is_file():
            raise FileNotFoundError("HYPER3CLIP_WANDB_ENV_FILE must point to an existing file.")
        paths = (path,)
    elif (_REPO_ROOT / "pyproject.toml").is_file():
        paths = (_REPO_ROOT / ".env", _REPO_ROOT.parent / ".env")
    else:
        return {}

    for path in paths:
        if not path.is_file():
            continue
        from dotenv import dotenv_values

        values = dotenv_values(path, interpolate=False)
        settings = {key: value for key in (*_ROUTE_KEYS, "WANDB_MODE") if (value := values.get(key))}
        if settings:
            return settings
    return {}


@contextmanager
def experiment_run(
    *, job_type: str, name: str, output_dir: Path, config: dict, group: str | None = None
) -> Iterator[Run | None]:
    """Open a configured W&B run, or yield None for local-only execution."""
    env_mode = os.environ.get("WANDB_MODE")
    if env_mode == "disabled":
        yield None
        return

    file_settings = _dotenv_settings()
    mode = env_mode or file_settings.get("WANDB_MODE")
    if mode == "disabled":
        yield None
        return

    offline = mode in ("offline", "dryrun")
    # Keep the endpoint, credentials, and run destination from the same source.
    file_route = "WANDB_API_KEY" in file_settings or (offline and any(key in file_settings for key in _ROUTE_KEYS))
    route = file_settings if file_route else os.environ

    api_key = route.get("WANDB_API_KEY")
    if not offline and not api_key:
        if mode:
            raise ValueError("Online W&B tracking requires WANDB_API_KEY.")
        yield None
        return

    project = route.get("WANDB_PROJECT")
    entity = route.get("WANDB_ENTITY")
    if not offline and not (project and entity):
        raise ValueError("Online W&B tracking requires WANDB_PROJECT and WANDB_ENTITY alongside WANDB_API_KEY.")

    try:
        import wandb
    except ModuleNotFoundError as error:
        if error.name != "wandb":
            raise
        raise RuntimeError(_INSTALL_HINT) from error

    settings = {"base_url": route.get("WANDB_BASE_URL") or _CLOUD_API}
    if not offline:
        settings["api_key"] = api_key

    output_dir.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        name=name,
        job_type=job_type,
        group=group,
        project=project or "hyper3-clip",
        entity=entity,
        mode=mode or "online",
        dir=str(output_dir),
        config=config,
        save_code=False,
        settings=settings,
    ) as run:
        yield run
