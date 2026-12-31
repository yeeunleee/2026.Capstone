"""Load the account-local configuration without touching robot hardware."""

from __future__ import annotations

import os
from pathlib import Path
import tomllib


def project_root() -> Path:
    """Find editable checkout or an explicitly activated installation."""
    selected = os.environ.get("CAPSTONE_MOBILE_ROOT")
    if selected:
        root = Path(selected).expanduser().resolve()
        if not (root / "config" / "mobile.toml").is_file():
            raise ValueError(f"CAPSTONE_MOBILE_ROOT has no config/mobile.toml: {root}")
        return root
    root = Path(__file__).resolve().parents[2]
    if (root / "config" / "mobile.toml").is_file():
        return root
    # Console scripts live below the project-local .venv/bin directory.
    import sys
    root = Path(sys.prefix).resolve().parent
    if (root / "config" / "mobile.toml").is_file():
        return root
    raise ValueError("Configuration not found; activate the project or pass --config.")


def load_config(path: str | Path | None = None) -> dict:
    selected = path or os.environ.get("CAPSTONE_MOBILE_CONFIG")
    config_path = Path(selected).expanduser().resolve() if selected else project_root() / "config" / "mobile.toml"
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    for section in ("piper", "teleop", "camera", "paths"):
        value = config.setdefault(section, {})
        if not isinstance(value, dict):
            raise ValueError(f"[{section}] must be a TOML table")
    root = config_path.parent.parent
    log_dir = Path(config["paths"].get("log_dir", "logs")).expanduser()
    config["paths"]["log_dir"] = str(log_dir if log_dir.is_absolute() else root / log_dir)
    return config
