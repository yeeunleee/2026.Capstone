"""Keep the isolated SAM3 worker alive across image-scoped requests."""
from pathlib import Path
import shutil
import time

import numpy as np

from .runtime_client import ROOT, asset_signature, worker_dir, require_gpu_clock_limit


class Sam3Engine:
    def __init__(self, factory=None):
        self.factory = factory
        self.session = None
        self.token = None
        self.key = None
        self.initialized = False
        self.loads = 0

    @property
    def session_active(self):
        return self.token is not None

    def checkpoint_key(self):
        import os
        checkpoint = Path(os.environ.get('CAPSTONE_SAM3_CHECKPOINT', ROOT/'assets/checkpoints/sam3/sam3.pt'))
        return asset_signature([checkpoint])

    def prepare(self, image):
        if self.factory is None:
            require_gpu_clock_limit()
        from .sam3_runtime import Sam3Session
        key = self.checkpoint_key()
        reused = self.session is not None and self.key == key and self.session.process.poll() is None
        if reused:
            runtime = self.session.set_image(image)
        else:
            self.close()
            self.session = (self.factory or Sam3Session)(image, worker_dir('sam3')/'images', retain_outputs=False)
            self.key = key
            self.loads += 1
            self.initialized = True
            runtime = self.session.info
        return dict(runtime, reused=reused, loads=self.loads,
                    initialization_s=0. if reused else runtime.get('startup_s', 0.))

    def handle(self, request):
        action = request['action']
        if action in ('begin', 'warmup', 'prepare'):
            if self.token is not None:
                raise ValueError('Another SAM3 image session is active')
            if action == 'prepare' and self.session is not None and self.key == self.checkpoint_key() and self.session.process.poll() is None:
                return dict(reused=True, loads=self.loads, initialization_s=0.)
            if action in ('warmup', 'prepare'):
                shape = request['image_shape']
                result = self.prepare(np.zeros((*shape, 3), np.uint8))
                if action == 'prepare':
                    return result
                # Exercise both text and interactive heads before declaring readiness.
                self.session.predict_text('object')
                try:
                    self.session.predict(shape[1]//2, shape[0]//2)
                except ValueError as error:
                    if 'mask containing' not in str(error):
                        raise
                return result
            image = np.load(request['image'], allow_pickle=False)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError('SAM3 image must be HxWx3 uint8')
            result = self.prepare(image)
            self.token = request['token']
            return dict(result, pid=self.session.process.pid)
        if request.get('token') != self.token or self.token is None:
            raise ValueError('SAM3 image session is stale or closed')
        if action == 'release':
            self.session.reset_image()
            self.token = None
            return dict(released=True)
        if action == 'mask':
            if self.factory is None:
                require_gpu_clock_limit()
            _, result = self.session.predict(request['x'], request['y'])
        elif action == 'objects':
            if self.factory is None:
                require_gpu_clock_limit()
            _, _, result = self.session.predict_text(request['prompt'], confidence=request['confidence'],
                diagnostic_confidence=request.get('diagnostic_confidence'))
        else:
            raise ValueError('Unknown SAM3 action')
        shutil.copyfile(result['mask_file'], request['output'])
        return dict(result, mask_file=request['output'], reused=True, loads=self.loads)

    def close(self):
        if self.session is not None:
            self.session.close()
        self.session = None
        self.key = self.token = None
        self.initialized = False

    def drain(self, *, cancel):
        if self.session is not None and (cancel or self.token is None):
            self.session.reset_image()
            self.token = None
