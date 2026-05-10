from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIGS_DIR


def load_config(name: str, configs_dir: Path = CONFIGS_DIR) -> dict[str, Any]:
    """Load `configs/<name>.yaml` and return its contents as a dict."""
    path = (configs_dir / name).with_suffix(".yaml") if not name.endswith((".yaml", ".yml")) else configs_dir / name
    with path.open("r") as fh:
        return yaml.safe_load(fh) or {}


def load_all() -> dict[str, dict[str, Any]]:
    """Load every YAML in the configs directory; key = filename stem."""
    return {p.stem: load_config(p.stem) for p in sorted(CONFIGS_DIR.glob("*.yaml"))}
