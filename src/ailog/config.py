"""Per-repo ailog configuration (ailog.toml)."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_FILE = "ailog.toml"
DEFAULT_MODEL = "voyage-code-3"
DEFAULT_DIMENSIONS = 1024
STORAGE_MODES = ("cache", "inline")


@dataclass
class Config:
    """Resolved ailog config. `storage` defaults to 'inline' when no config
    file exists, so repos created before `ailog init` keep working."""

    storage: str = "inline"
    model: str = DEFAULT_MODEL
    dimensions: int = DEFAULT_DIMENSIONS


def config_path(repo_dir: Path) -> Path:
    return repo_dir / CONFIG_FILE


def load_config(repo_dir: Path) -> Config:
    """Load ailog.toml from a repo directory, or return defaults if absent."""
    path = config_path(repo_dir)
    if not path.exists():
        return Config()
    with path.open("rb") as f:
        data = tomllib.load(f)
    section = data.get("ailog", data)
    storage = section.get("storage", "inline")
    if storage not in STORAGE_MODES:
        storage = "inline"
    return Config(
        storage=storage,
        model=section.get("model", DEFAULT_MODEL),
        dimensions=int(section.get("dimensions", DEFAULT_DIMENSIONS)),
    )


def write_config(repo_dir: Path, config: Config) -> Path:
    """Write ailog.toml for a repo directory."""
    path = config_path(repo_dir)
    path.write_text(
        "# ailog configuration — commit this file.\n"
        "[ailog]\n"
        f'storage = "{config.storage}"      # "cache" or "inline"\n'
        f'model = "{config.model}"\n'
        f"dimensions = {config.dimensions}\n"
    )
    return path
