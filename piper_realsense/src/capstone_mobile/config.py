"""Load the account-local configuration without touching robot hardware."""

from __future__ import annotations

import os
import json
import hashlib
import xml.etree.ElementTree as ET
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
    # Workspace-wide model selection also applies to joint-space hold/jog/park.
    # Device identity/firmware allowlists remain in the requested TOML file.
    profiles_path = Path(__file__).resolve().parents[3]/'grasp_pipeline/config/robot_profiles.json'
    if profiles_path.is_file():
        profiles = json.loads(profiles_path.read_text())
        profile = profiles['profiles'][profiles['active']]
        config['piper']['robot_profile'] = profiles['active']
        if profile['fk_backend'] == 'urdf':
            model = (profiles_path.parent.parent/profile['fk_urdf']).resolve()
            if hashlib.sha256(model.read_bytes()).hexdigest() != profile['fk_urdf_sha256']:
                raise ValueError('Selected PiPER URDF changed')
            robot = ET.parse(model).getroot()
            config['piper']['model_limits_rad'] = [
                [float(robot.find(f"joint[@name='joint{i}']/limit").get(k)) for k in ('lower', 'upper')]
                for i in range(1, 7)]
            config['piper']['kinematic_urdf_sha256'] = profile['fk_urdf_sha256']
    return config
