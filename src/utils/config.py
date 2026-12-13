"""Single access point for configs/*.yaml and the project-relative paths they define."""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/config.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.config import ...) or run a script in scripts/.")

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Dict

import yaml

# Fixed from this file's location, so configs resolve no matter which directory a script runs from
ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "configs"


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Safely load a YAML configuration file and validate it returns a mapping."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: '{file_path}'")

    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in '{file_path}'")

    return data


@dataclass(frozen=True)
class ProjectConfig:
    """Bundled configuration dictionaries for the Visionborn benchmark pipeline."""

    paths: Dict[str, Any]
    camera: Dict[str, Any]
    benchmark: Dict[str, Any]
    root_dir: Path

    def resolve_path(self, relative_path: str | Path) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(relative_path)
        return p if p.is_absolute() else (self.root_dir / p)

    def path(self, *keys: str) -> Path:
        """Absolute path for a paths.yaml entry, e.g. path("database", "sqlite_path")."""
        node: Any = self.paths
        for key in keys:
            node = node[key]
        return self.resolve_path(node)


def load_project_config(
    config_dir: str | Path = CONFIG_DIR,
    root_dir: str | Path | None = None,
) -> ProjectConfig:
    """Load paths.yaml, camera.yaml, and benchmark.yaml in one call."""
    resolved_root = Path(root_dir).resolve() if root_dir else ROOT_DIR
    cfg_dir = Path(config_dir)
    if not cfg_dir.is_absolute():
        cfg_dir = resolved_root / cfg_dir

    return ProjectConfig(
        paths=load_yaml(cfg_dir / "paths.yaml"),
        camera=load_yaml(cfg_dir / "camera.yaml"),
        benchmark=load_yaml(cfg_dir / "benchmark.yaml"),
        root_dir=resolved_root,
    )


@cache
def get_config() -> ProjectConfig:
    """The project's default configs, loaded once per process and shared by every module."""
    return load_project_config()
