"""Feedback-only RGB-D capture using the existing hardware environment."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
from .frames import import_snapshot
from .review import render_depth


def capture_snapshot(root: Path, out: Path, *, with_robot=False,
                     mobile_config: Path | None = None) -> Path:
    old = root.parent/'rgbd_capture'
    mobile = root.parent/'piper_realsense'
    raw = out.resolve()/'raw'
    config = (mobile_config or mobile/'config/mobile.toml').resolve()
    command = [str(mobile/'.venv/bin/python'), str(old/'src/capstone_grasp/hardware_worker.py'),
               '--mobile-root', str(mobile), '--mobile-config', str(config),
               '--out', str(raw), '--frames', '5', '--hz', '2']
    if with_robot:
        command.append('--robot-feedback')
    subprocess.run(command, check=True, timeout=60)
    status = json.loads((raw/'worker_status.json').read_text())
    if status.get('robot_error') or (with_robot and not status.get('robot_feedback_available')):
        raise ValueError(f"Robot feedback unavailable: {status.get('robot_error')}")
    convert = ('import sys; from pathlib import Path; from capstone_grasp.perception import load_native_snapshot; '
               'load_native_snapshot(Path(sys.argv[1])).save(Path(sys.argv[2]))')
    snapshot = raw/'snapshot.npz'
    subprocess.run([str(old/'.venv/bin/python'), '-c', convert, str(raw/'native.npz'), str(snapshot)],
                   cwd=old, env=dict(os.environ, PYTHONPATH=str(old/'src')), check=True, timeout=60)
    frame = import_snapshot(snapshot)
    frame.save(out/'frame.npz')
    render_depth(out/'depth.png', frame)
    return snapshot
