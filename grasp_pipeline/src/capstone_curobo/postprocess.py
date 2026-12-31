"""One CPU-only review worker per command, fed immutable file-based jobs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

from .diagnostics import atomic_json


class ReviewQueue:
    def __init__(self, root, out):
        self.root, self.out = Path(root), Path(out).resolve()
        self.spool = self.out/'postprocess'
        self.manifest = self.out/'postprocess.json'
        self.count = 0
        self.released = 0
        self.process = self.log = None
        self.start_error = None

    def submit(self, operation, **arguments):
        self.spool.mkdir(parents=True, exist_ok=True)
        job = dict(id=self.count, operation=operation, arguments=arguments,
                   enqueued_monotonic_s=time.monotonic())
        atomic_json(self.spool/f'{self.count:06}.pending.json', job)
        self.count += 1
        atomic_json(self.manifest, dict(status='queued', submitted=self.count,
                                       results=str(self.spool), cpu_only=True))

    def release(self):
        """Called after execution checks, so rendering cannot delay planning."""
        for index in range(self.released, self.count):
            (self.spool/f'{index:06}.pending.json').replace(self.spool/f'{index:06}.job.json')
        self.released = self.count
        if self.process is not None or self.start_error is not None or not self.count:
            return
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   NUMEXPR_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg')
        # Inherits the already prepared source environment without touching CUDA.
        env['PYTHONPATH'] = str(self.root/'src')
        self.log = (self.spool/'worker.log').open('a')
        try:
            self.process = subprocess.Popen([sys.executable, '-u', '-m',
                'capstone_curobo.postprocess', '--worker', str(self.spool)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log, env=env)
        except OSError as error:
            self.start_error = str(error)
            self.log.close()
            self.log = None

    def close(self, *, cancel=False):
        if not self.count:
            return
        if not cancel:
            self.release()
        process = self.process
        interrupted = None
        try:
            if process is not None:
                if process.stdin is not None and not process.stdin.closed:
                    process.stdin.close()  # EOF: finish all published jobs, then exit.
                try:
                    process.wait(timeout=2. if cancel else 60.)
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                    if isinstance(error, KeyboardInterrupt):
                        interrupted, cancel = error, True
                    process.terminate()
                    try:
                        process.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5.)
            counts = dict(completed=0, failed=0, cancelled=0)
            for index in range(self.count):
                result_path = self.spool/f'{index:06}.result.json'
                if result_path.is_file():
                    result = json.loads(result_path.read_text())
                else:
                    result = dict(id=index, status='cancelled' if cancel else 'failed',
                                  error=self.start_error or 'Review worker stopped before completing this job')
                    atomic_json(result_path, result)
                counts[result['status']] += 1
            status = 'cancelled' if cancel else 'failed' if counts['failed'] else 'completed'
            atomic_json(self.manifest, dict(status=status, submitted=self.count, **counts,
                results=str(self.spool), cpu_only=True,
                worker_exit_code=None if process is None else process.returncode))
        finally:
            if self.log is not None:
                self.log.close()
                self.log = None
        if interrupted is not None:
            raise interrupted


def render_job(job):
    """Publish completed images atomically; never mutate plan/input records."""
    from .frames import DepthFrame
    from .review import render_depth, render_review, save_snapshot_rgb
    operation, arguments = job['operation'], job['arguments']
    if operation in ('depth', 'snapshot_rgb'):
        output = Path(arguments['output'])
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.review-', dir=output.parent) as temporary:
            image = Path(temporary)/output.name
            if operation == 'depth':
                render_depth(image, DepthFrame.load(arguments['frame']),
                             box=arguments.get('box'), seed=arguments.get('seed'))
            else:
                save_snapshot_rgb(image, Path(arguments['snapshot']))
            image.replace(output)
    elif operation == 'review':
        output = Path(arguments['output'])
        output.parent.mkdir(parents=True, exist_ok=True)
        options = {key: Path(arguments[key]) for key in ('map_path', 'grasps_path', 'plan_path') if key in arguments}
        with tempfile.TemporaryDirectory(prefix='.review-', dir=output.parent) as temporary:
            render_review(Path(temporary), **options)
            output.mkdir(exist_ok=True)
            for image in Path(temporary).glob('*.png'):
                image.replace(output/image.name)
    else:
        raise ValueError(f'Unknown review operation: {operation}')


def work(spool, *, input_stream=None):
    stream = sys.stdin if input_stream is None else input_stream
    os.nice(10)
    index, draining = 0, False
    while True:
        if not draining and select.select([stream], [], [], 0)[0]:
            if not stream.readline():
                draining = True
        path = spool/f'{index:06}.job.json'
        if not path.is_file():
            if draining:
                return
            time.sleep(.05)
            continue
        started = time.monotonic()
        result = dict(id=index, status='running', started_monotonic_s=started)
        try:
            job = json.loads(path.read_text())
            result.update(operation=job['operation'], queue_s=started-job['enqueued_monotonic_s'])
            render_job(job)
            result['status'] = 'completed'
        except Exception as error:
            result.update(status='failed', error=f'{type(error).__name__}: {error}')
        result.update(elapsed_s=time.monotonic()-started, finished_monotonic_s=time.monotonic())
        atomic_json(spool/f'{index:06}.result.json', result)
        index += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path, required=True)
    args = parser.parse_args()
    work(args.worker)


if __name__ == '__main__':
    main()
