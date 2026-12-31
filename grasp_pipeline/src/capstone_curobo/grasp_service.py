"""Resident PiPER GraspGenX adapter, including the existing raw trace contract."""
from pathlib import Path
import os
import time
import numpy as np

from .runtime_client import ROOT, asset_signature, require_gpu_clock_limit


class GraspEngine:
    def __init__(self, factory=None):
        self.factory = factory
        self.generator = None
        self.key = None
        self.initialized = False
        self.loads = 0

    def prepare(self, assets, fast):
        if self.factory is None:
            require_gpu_clock_limit()
        assets = Path(assets).resolve()
        checkpoints = assets/'checkpoints/release'
        files = [assets/'piper_hand.json']+[
            checkpoints/name for name in ('gen/config.yaml', 'gen/epoch_736.pth',
                                         'dis/config.yaml', 'dis/epoch_1056.pth')]
        if fast:
            native = Path(os.environ.get('GRASPGENX_CPP_RUNTIME_ARTIFACTS', assets/'native/thor-sm110-d200'))
            library = Path(os.environ.get('GRASPGENX_CPP_RUNTIME_LIBRARY', ROOT/'build/lib/libgraspgenx_runtime.so'))
            files += [library]+sorted(p for p in native.rglob('*') if p.is_file())
        key = (asset_signature(files), bool(fast))
        reused = self.generator is not None and self.key == key
        started = time.perf_counter()
        if not reused:
            # Release an incompatible engine before allocating its replacement.
            self.close()
            if self.factory is None:
                from .app import prepare_runtime
                from .grasping import GraspGenerator
                prepare_runtime()
                factory = GraspGenerator
            else:
                factory = self.factory
            self.generator = factory(assets, fast=fast)
            self.key = key
            self.loads += 1
            self.initialized = True
        return dict(reused=reused, initialization_s=0. if reused else time.perf_counter()-started,
                    loads=self.loads, native_fast=bool(fast))

    def handle(self, request):
        action = request['action']
        if action not in ('prepare', 'warmup', 'generate'):
            raise ValueError('Unknown grasp action')
        stats = self.prepare(request.get('assets', ROOT/'assets'), request.get('fast', True))
        if action == 'prepare':
            return stats
        started = time.perf_counter()
        if action == 'warmup':
            points = np.random.default_rng(0).uniform(-.025, .025, (2048, 3)).astype(np.float32)
            self.generator.generate(points)
        else:
            points = np.load(request['points'], allow_pickle=False)
            poses, scores = self.generator.generate(points, threshold=request['threshold'],
                top_k=request.get('top_k'), trace_path=Path(request['trace']))
            np.savez_compressed(request['output'], poses=poses, scores=scores,
                                source_ids=self.generator.selected_source_ids)
        stats['inference_s'] = time.perf_counter()-started
        return stats

    def close(self):
        if self.generator is not None:
            self.generator.close()
        self.generator = None
        self.key = None
        self.initialized = False
