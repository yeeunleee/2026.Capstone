"""File-backed progress and review data; never opens a robot or camera."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import warnings

import numpy as np


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def progress(out: Path, stage: str, **details) -> None:
    """Publish one read-only viewer update without affecting execution decisions."""
    try:
        atomic_json(Path(out)/'live.json', dict(stage=stage, updated_at=time.time(), **details))
    except OSError as exc:
        warnings.warn(f'Could not write visualization progress: {exc}')


def save_npz(path: Path, **arrays) -> None:
    """Readers see a complete archive, even while the pipeline is running."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def as_array(value):
    if value is None:
        return None
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    if not isinstance(value, (np.ndarray, list, tuple)):
        return None
    value = np.asarray(value)
    return value if value.size and np.issubdtype(value.dtype, np.number) and np.isfinite(value).all() else None


def ik_details(result, joint_names: list[str], position_tolerance=.005, orientation_tolerance=.05) -> dict:
    """Copy the returned solution before the solver reuses its CUDA buffers."""
    record = dict(joint_names=list(joint_names), position_tolerance_m=position_tolerance,
                  orientation_tolerance=orientation_tolerance)
    q = as_array(getattr(result, 'solution', None))
    if q is None:
        q = as_array(getattr(getattr(result, 'js_solution', None), 'position', None))
    if q is not None and q.shape[-1] == len(joint_names):
        record['returned_q_rad'] = q.reshape(-1, len(joint_names))[0].tolist()
    metrics = getattr(result, 'metrics', None)
    constraints = getattr(getattr(metrics, 'costs_and_constraints', None), 'constraints', None)
    names, values = getattr(constraints, 'names', None), getattr(constraints, 'values', None)
    if isinstance(names, (list, tuple)) and isinstance(values, (list, tuple)):
        record['constraint_metrics'] = {}
        for name, value in zip(names, values):
            array = as_array(value)
            if array is not None:
                record['constraint_metrics'][str(name)] = dict(min=float(array.min()), max=float(array.max()),
                    scope='returned metrics; may include multiple optimized seeds')
    return record


def load_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def start_viewer(run: Path, *, port=0, open_browser=True, robot: Path | None = None) -> dict:
    """Launch an independent viewer so planning/failure never closes the page."""
    import subprocess
    import sys
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'capstone_curobo.viewer', str(run), '--port', str(port)]
    if not open_browser:
        command.append('--no-browser')
    if robot:
        command.extend(['--robot', str(Path(robot).resolve())])
    # Inherit the activated project environment, not device ownership.
    with (run/'viewer.log').open('a') as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   start_new_session=True, env=os.environ.copy())
    import threading

    def announce():
        for _ in range(100):
            record = load_json(run/'viewer.json')
            if record.get('pid') == process.pid:
                print(f'3D grasp review: {record["url"]}', flush=True)
                return
            if process.poll() is not None:
                print(f'Viewer exited; see {run / "viewer.log"}', flush=True)
                return
            time.sleep(.1)

    threading.Thread(target=announce, daemon=True).start()
    return dict(pid=process.pid, log=str(run/'viewer.log'))


def start_prompt_viewer(run: Path, *, open_browser=True) -> dict:
    """Keep the 2D segmentation page alive after a failed/empty grasp command."""
    import subprocess
    import sys
    import threading
    run = Path(run).resolve()
    command = [sys.executable, '-m', 'capstone_curobo.prompt_viewer', str(run)]
    if not open_browser:
        command.append('--no-browser')
    with (run/'prompt-viewer.log').open('a') as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   start_new_session=True, env=os.environ.copy())

    def announce():
        for _ in range(100):
            record = load_json(run/'prompt-viewer.json')
            if record.get('pid') == process.pid:
                print(f'SAM3 segmentation review: {record["url"]}', flush=True)
                return
            if process.poll() is not None:
                print(f'SAM3 viewer exited; see {run / "prompt-viewer.log"}', flush=True)
                return
            time.sleep(.1)

    threading.Thread(target=announce, daemon=True).start()
    return dict(pid=process.pid, log=str(run/'prompt-viewer.log'))
