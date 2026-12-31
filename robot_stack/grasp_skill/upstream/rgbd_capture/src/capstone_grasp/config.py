from __future__ import annotations

import json
from pathlib import Path
import sys
import tomllib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(path: str | Path | None = None) -> dict:
    path = Path(path or ROOT / "config/grasp.toml").resolve()
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = str((path.parent / value).resolve())
    for section in ("vision", "grasp", "robot", "collision", "calibration"):
        if not isinstance(cfg.get(section), dict):
            raise ValueError(f"Missing configuration table: {section}")
    def positive(table, keys):
        for key in keys:
            v = table[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
                raise ValueError(f"Invalid positive setting {key}: {v}")
    positive(cfg["vision"], ["confidence", "min_depth_m", "max_depth_m", "min_points", "voxel_m"])
    positive(cfg["grasp"], ["pregrasp_m", "lift_m", "clearance_m", "min_height_m", "min_width_m",
              "max_width_m", "finger_length_m", "finger_thickness_m", "finger_depth_m",
              "palm_height_m", "cartesian_step_m", "joint_step_rad", "max_joint_jump_rad"])
    positive(cfg["robot"], ["speed_percent", "force_n", "freshness_s", "plan_max_age_s",
                           "waypoint_timeout_s", "position_tolerance_rad", "settle_s", "target_tolerance_m"])
    positive(cfg["collision"], ["margin_m", "camera_radius_m"])
    positive(cfg["calibration"], ["min_samples", "translation_rms_m", "rotation_rms_deg", "max_reprojection_px"])
    if not 0 < cfg["vision"]["confidence"] <= 1 or cfg["vision"]["min_depth_m"] >= cfg["vision"]["max_depth_m"]:
        raise ValueError("Invalid vision confidence/depth range")
    if type(cfg["vision"]["erosion_px"]) is not int or cfg["vision"]["erosion_px"] < 0:
        raise ValueError("erosion_px must be a nonnegative integer")
    lo, hi = np.array(cfg["grasp"]["workspace_min"]), np.array(cfg["grasp"]["workspace_max"])
    if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
        raise ValueError("Invalid base-frame workspace")
    if not np.isfinite(cfg["grasp"]["support_z_m"]):
        raise ValueError("Invalid support plane")
    if not 0 < cfg["grasp"]["min_width_m"] < cfg["grasp"]["max_width_m"] <= .08:
        raise ValueError("Gripper width must be within 0..0.08m")
    r = cfg["robot"]
    if type(r["speed_percent"]) is not int or not 1 <= r["speed_percent"] <= 10 or not 0 < r["force_n"] <= 1:
        raise ValueError("Initial controller is limited to 10% speed and 1N")
    if not .05 <= r["freshness_s"] <= .25:
        raise ValueError("freshness_s must be 0.05..0.25")
    radii = np.asarray(cfg["collision"]["link_radii_m"])
    if radii.shape != (6,) or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("Six positive link capsule radii are required")
    for key in ("geometry_verified", "workspace_verified"):
        if type(cfg["collision"][key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for box in cfg["collision"].get("boxes", []):
        a, b = np.asarray(box["min"]), np.asarray(box["max"])
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite([a,b]).all() or np.any(a >= b):
            raise ValueError("Invalid collision AABB")
    cfg["config_path"] = str(path)
    return cfg


def mobile_modules(cfg):
    source = Path(cfg["paths"]["mobile_root"]) / "src"
    if not (source / "capstone_mobile/piper.py").is_file():
        raise ValueError(f"Existing capstone_mobile source not found: {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
