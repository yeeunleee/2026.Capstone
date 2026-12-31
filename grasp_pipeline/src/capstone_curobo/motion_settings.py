"""One validated speed policy for planning and execution."""
from contextlib import contextmanager
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import math
import os
import tomllib


CONFIG_PATH = Path(__file__).resolve().parents[2]/'config/motion.toml'
SPEED_SCALE_ENV = 'CAPSTONE_ARM_SPEED_SCALE'


def validate_speed_scale(value):
    if isinstance(value, bool):
        raise ValueError('speed-scale must be between 0.25 and 4')
    value = float(value)
    if not math.isfinite(value) or not .25 <= value <= 4.:
        raise ValueError('speed-scale must be between 0.25 and 4')
    return value


@contextmanager
def speed_scale_environment(value):
    """Propagate a per-command override to planner and execution subprocesses."""
    previous = os.environ.get(SPEED_SCALE_ENV)
    if value is not None:
        os.environ[SPEED_SCALE_ENV] = str(validate_speed_scale(value))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(SPEED_SCALE_ENV, None)
        else:
            os.environ[SPEED_SCALE_ENV] = previous


@dataclass(frozen=True)
class MotionSettings:
    max_velocity_rad_s: float = .2
    controller_speed_percent: int = 10
    command_rate_hz: float = 100.
    max_schedule_lag_s: float = .05
    planner_idle_timeout_s: float = 1200.
    speed_scale: float = 1.

    def __post_init__(self):
        validate_speed_scale(self.speed_scale)
        for name, low, high in [('max_velocity_rad_s', .01, .8), ('command_rate_hz', 20., 200.),
                                ('max_schedule_lag_s', .005, .25), ('planner_idle_timeout_s', 30., 86400.)]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} must be within [{low}, {high}]')
        if type(self.controller_speed_percent) is not int or not 1 <= self.controller_speed_percent <= 40:
            raise ValueError('controller_speed_percent must be an integer within [1, 40]')

    def record(self):
        return asdict(self)


def load_motion_settings(path=None):
    path = CONFIG_PATH if path is None else Path(path)
    with path.open('rb') as stream:
        values = tomllib.load(stream)
    configured_scale = values.pop('speed_scale', 2.)
    values.pop('pick_speed_scale', None)
    scale = validate_speed_scale(os.environ.get(SPEED_SCALE_ENV, configured_scale))
    try:
        baseline = MotionSettings(**values)
    except TypeError as exc:
        raise ValueError('Unknown motion setting: '+str(exc)) from exc
    return replace(baseline, speed_scale=scale,
                   max_velocity_rad_s=max(.01, min(.8, baseline.max_velocity_rad_s*scale)),
                   controller_speed_percent=min(40, max(1, round(baseline.controller_speed_percent*scale))))


def default_pick_speed_scale(path=None):
    with Path(path or CONFIG_PATH).open('rb') as stream:
        return validate_speed_scale(tomllib.load(stream).get('pick_speed_scale', 4.))
