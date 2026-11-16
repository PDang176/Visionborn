"""Single access point for configs/*.yaml and the project-relative paths they define."""
from functools import cache
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "configs"


@cache
def load(name):
    """Parsed configs/<name>.yaml, e.g. load("benchmark")["identifiers"]["ocr"]."""
    with open(CONFIG_DIR / f"{name}.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def path(*keys):
    """Absolute path for a paths.yaml entry, e.g. path("database", "sqlite_path")."""
    node = load("paths")
    for key in keys:
        node = node[key]
    return ROOT_DIR / node
