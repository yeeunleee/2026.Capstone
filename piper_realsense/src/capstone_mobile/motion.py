"""Shared arm speed multiplier, without importing the GPU environment."""
import math
import os
from pathlib import Path
import tomllib


CONFIG_PATH = Path(__file__).resolve().parents[3]/'grasp_pipeline/config/motion.toml'


def resolve_speed_scale(value=None):
    if value is None:
        value = os.environ.get('CAPSTONE_ARM_SPEED_SCALE')
        if value is None:
            if CONFIG_PATH.is_file():
                with CONFIG_PATH.open('rb') as stream:
                    value = tomllib.load(stream).get('speed_scale', 2.)
            else:
                value = 2.
    if isinstance(value, bool):
        raise ValueError('speed-scale must be between 0.25 and 4')
    value = float(value)
    if not math.isfinite(value) or not .25 <= value <= 4.:
        raise ValueError('speed-scale must be between 0.25 and 4')
    return value
