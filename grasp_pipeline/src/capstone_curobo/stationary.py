"""Capture evidence checks shared by early rejection and final execution."""
from __future__ import annotations


class CaptureNotStationary(ValueError):
    """A fresh capture failed its stationary check; it cannot be used to plan."""


def stationary_failure(observation: dict) -> str | None:
    if observation.get('robot_stationary') is True:
        return None
    if observation.get('robot_stationary') is not False:
        return 'capture-time stationary feedback missing'
    evidence = observation.get('stationary_feedback') or {}
    details = []
    if evidence.get('reason'):
        details.append(str(evidence['reason']))
    if evidence.get('duration_s') is not None:
        details.append(f"observed {evidence['duration_s']:.3f} s / required 0.500 s")
    if evidence.get('max_joint_delta_rad') is not None:
        details.append(f"joint variation {evidence['max_joint_delta_rad']:.6f} rad / limit 0.075 rad")
    return 'capture-time stationary check failed'+(': '+'; '.join(details) if details else '')


def require_stationary(observation: dict) -> None:
    reason = stationary_failure(observation)
    if reason:
        if observation.get('robot_stationary') is False:
            raise CaptureNotStationary(reason)
        raise ValueError(reason)
