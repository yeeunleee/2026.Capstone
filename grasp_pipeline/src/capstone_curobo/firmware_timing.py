"""Time-only trajectory fitting to measured PiPER joint limits. No devices."""
from __future__ import annotations

import numpy as np


JOINTS = [f'joint{i}' for i in range(1, 7)]
LIMIT_MARGIN = .95


def normalize_limits(records):
    if not isinstance(records, (list, tuple)) or len(records) != 6:
        raise ValueError('Firmware timing requires six measured joint limit records')
    result = []
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict) or 'error' in record:
            raise ValueError(f'Firmware joint{index} limits are missing')
        joint = record.get('joint', index)
        if isinstance(joint, bool) or joint != index:
            raise ValueError('Firmware limits must be ordered joint1..joint6')
        try:
            if any(isinstance(record[key], bool) for key in ('max_velocity_rad_s', 'max_acceleration_rad_s2')):
                raise ValueError('Boolean dynamic limit')
            velocity = float(record['max_velocity_rad_s'])
            acceleration = float(record['max_acceleration_rad_s2'])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'Firmware joint{index} dynamic limits are missing') from error
        if (not np.isfinite(velocity) or not 0 < velocity <= 2*np.pi
                or not np.isfinite(acceleration) or not 0 < acceleration <= 20):
            raise ValueError(f'Firmware joint{index} dynamic limits are invalid')
        result.append(dict(record, joint=index, max_velocity_rad_s=velocity,
                           max_acceleration_rad_s2=acceleration))
    return result


def phase_peaks(phase):
    positions = np.asarray(phase['position'], dtype=float)
    names = phase.get('joint_names', JOINTS)
    dt = float(phase['dt_s'])
    if (positions.ndim != 2 or positions.shape[1] != 6 or len(positions) < 2
            or len(names) != 6 or set(names) != set(JOINTS)
            or not np.isfinite(positions).all() or not np.isfinite(dt) or dt <= 0):
        raise ValueError('Invalid trajectory for firmware retiming')
    velocity = np.max(np.abs(np.diff(positions, axis=0)/dt), axis=0)
    acceleration = (np.max(np.abs(np.diff(positions, n=2, axis=0)/dt**2), axis=0)
                    if len(positions) > 2 else np.zeros(6))
    for field, peak in (('velocity', velocity), ('acceleration', acceleration)):
        if field in phase:
            derivative = np.asarray(phase[field], dtype=float)
            if derivative.shape != positions.shape or not np.isfinite(derivative).all():
                raise ValueError(f'Invalid trajectory {field} for firmware retiming')
            np.maximum(peak, np.max(np.abs(derivative), axis=0), out=peak)
    return list(names), velocity, acceleration


def retime_to_firmware(phases, records, max_velocity, *, margin=LIMIT_MARGIN):
    """Stretch each stopped phase just enough to satisfy joint v/a limits.

    Joint positions never change. Derivatives scale with the same clock:
    velocity/s, acceleration/s^2, jerk/s^3. The margin avoids roundoff/readback
    differences at a hard firmware boundary; it never raises a firmware limit.
    """
    limits = normalize_limits(records)
    if not np.isfinite(max_velocity) or max_velocity <= 0 or not 0 < margin <= 1:
        raise ValueError('Invalid firmware timing velocity/margin')
    table = {f"joint{record['joint']}": record for record in limits}
    report = dict(available=True, margin=margin, limits=limits, phases={})
    for name, phase in phases.items():
        names, velocity, acceleration = phase_peaks(phase)
        velocity_bounds = np.array([min(max_velocity, table[joint]['max_velocity_rad_s']*margin) for joint in names])
        acceleration_bounds = np.array([table[joint]['max_acceleration_rad_s2']*margin for joint in names])
        old_dt = float(phase['dt_s'])
        factor = max(1., .005/old_dt, float(np.max(velocity/velocity_bounds)),
                     float(np.sqrt(np.max(acceleration/acceleration_bounds))))
        if factor > 1.+1e-12:
            factor *= 1.+1e-9
        else:
            factor = 1.
        phase['dt_s'] = float(old_dt*factor)
        phase['time_s'] = (np.arange(len(phase['position']))*phase['dt_s']).tolist()
        for field, power in (('velocity', 1), ('acceleration', 2), ('jerk', 3)):
            if field in phase:
                phase[field] = (np.asarray(phase[field])/factor**power).tolist()
        report['phases'][name] = dict(time_scale=factor,
            duration_before_s=(len(phase['position'])-1)*old_dt,
            duration_after_s=phase['time_s'][-1], joint_names=names,
            velocity_before_rad_s=velocity.tolist(), acceleration_before_rad_s2=acceleration.tolist(),
            velocity_after_rad_s=(velocity/factor).tolist(),
            acceleration_after_rad_s2=(acceleration/factor**2).tolist())
    return report


def check_firmware_timing(phases, records):
    """Reject timing violations using the measured hard limits, without changing it."""
    limits = normalize_limits(records)
    table = {f"joint{record['joint']}": record for record in limits}
    for name, phase in phases.items():
        names, velocity, acceleration = phase_peaks(phase)
        for index, joint in enumerate(names):
            if velocity[index] > table[joint]['max_velocity_rad_s']:
                raise ValueError(f"Trajectory exceeds firmware velocity limit: {name} {joint} "
                                 f"{velocity[index]:.6f} > {table[joint]['max_velocity_rad_s']:.6f} rad/s")
            if acceleration[index] > table[joint]['max_acceleration_rad_s2']:
                raise ValueError(f"Trajectory exceeds firmware acceleration limit: {name} {joint} "
                                 f"{acceleration[index]:.6f} > {table[joint]['max_acceleration_rad_s2']:.6f} rad/s^2")
