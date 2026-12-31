"""Command-local resources shared by nested pick/all cycles, never global daemons."""
from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import sys

from .postprocess import ReviewQueue


_CURRENT = ContextVar('pick_run_resources', default=None)


def current_run():
    return _CURRENT.get()


def defer_review(operation, **arguments):
    resources = current_run()
    if resources is None:
        return False
    resources.reviews.submit(operation, **arguments)
    return True


def release_reviews():
    resources = current_run()
    if resources is not None:
        resources.reviews.release()


class RunResources:
    def __init__(self, root, out, mobile_config):
        from .capture import ResidentCapture
        self.root = Path(root).resolve()
        self.out = Path(out).resolve()
        self.config = Path(mobile_config or self.root.parent/'piper_realsense/config/mobile.toml').resolve()
        self.camera = ResidentCapture(self.root, self.out, self.config)
        self.reviews = ReviewQueue(self.root, self.out)
        self.lookahead = None

    def close(self, *, cancel):
        error = None
        if self.lookahead is not None:
            try:
                self.lookahead.close(cancel=cancel)
            except BaseException as lookahead_error:
                error = lookahead_error
        try:
            self.camera.close()
        except BaseException as camera_error:
            if error is None:
                error = camera_error
        finally:
            self.reviews.close(cancel=cancel or error is not None)
        if error is not None:
            raise error


def run_scoped(function):
    """A direct single pick or batch owns resources; nested picks reuse them."""
    @wraps(function)
    def wrapped(root, out, **options):
        resources = current_run()
        if resources is not None:
            config = Path(options.get('mobile_config') or resources.config).resolve()
            if Path(root).resolve() != resources.root or config != resources.config:
                raise ValueError('Nested pick cannot change the camera/device profile')
            try:
                return function(root, out, **options)
            finally:
                if sys.exc_info()[0] is None:
                    resources.reviews.release()
        resources = RunResources(root, out, options.get('mobile_config'))
        token = _CURRENT.set(resources)
        try:
            return function(root, out, **options)
        finally:
            error = sys.exc_info()[1]
            _CURRENT.reset(token)
            try:
                resources.close(cancel=error is not None)
            except Exception as cleanup_error:
                if error is None:
                    raise
                error.add_note(f'Run cleanup also failed: {cleanup_error}')
    return wrapped
