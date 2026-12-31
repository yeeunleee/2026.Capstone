"""GraspGenX integration. Returned poses refer to the model's gripper BASE."""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
from .frames import rigid_transform
from .candidate_selection import NUM_CANDIDATES, NO_SCORE_THRESHOLD


class GraspGenerator:
    def __init__(self, assets: Path, *, fast=False, candidates=NUM_CANDIDATES):
        assets = assets.resolve()
        checkpoint = assets/'checkpoints'/'release'
        for path in (checkpoint/'gen'/'config.yaml', checkpoint/'gen'/'epoch_736.pth',
                     checkpoint/'dis'/'config.yaml', checkpoint/'dis'/'epoch_1056.pth', assets/'piper_hand.json'):
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}; run curobo-grasp fetch-assets')
        # Both existing roots prevent upstream's on-import auto-cloning.
        os.environ['GRASPGENX_CHECKPOINT_DIR'] = str(assets/'checkpoints')
        os.environ['GRASPGENX_GRIPPER_CFG_DIR'] = str(assets)
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.utils.checkpoint_io import load_model_cfg
        description = json.loads((assets/'piper_hand.json').read_text())
        # Terminals sourced before this change still point at the old bundled
        # domain. Custom artifact paths remain explicit operator overrides.
        artifact_key = 'GRASPGENX_CPP_RUNTIME_ARTIFACTS'
        old_domain = assets/'native/thor-sm110'
        if candidates == NUM_CANDIDATES and (artifact_key not in os.environ
                or Path(os.environ[artifact_key]).resolve() == old_domain):
            os.environ[artifact_key] = str(assets/'native/thor-sm110-d200')
        sweep = description['sweep_volume']
        params = dict(extents_open=sweep['extents'], offset_open=sweep['offset'],
                      extents_mid=sweep['extents2'], offset_mid=sweep['offset2'],
                      fingertip_depth=description['fingertip'][2], gripper_type=0)
        cfg = load_model_cfg(checkpoint/'gen', checkpoint/'dis',
                             gen_pth='epoch_736.pth', dis_pth='epoch_1056.pth')
        self.sampler = GraspGenXSampler.from_sweep_volume(cfg, params,
            use_fast_inference=fast, diffusion_grasps=candidates, obb_grasps=50)
        if fast and not self.sampler.using_fast_inference:
            raise RuntimeError('Native inference requested but not active; no silent fallback')
        self.candidates = candidates
        self.description = description

    def close(self):
        """Drain and release native resources before replacing a resident model."""
        sampler = getattr(self, 'sampler', None)
        if sampler is not None:
            runtime = getattr(sampler.model, 'native_cpp_runtime', None)
            if runtime is not None:
                runtime.close()
            self.sampler = None
        self.last_trace = None

    def generate(self, points: np.ndarray, *, top_k=None, threshold=NO_SCORE_THRESHOLD,
                 trace_path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from graspgenx.grasp_server import GraspGenXSampler
        top_k = self.candidates if top_k is None else top_k
        if type(top_k) is not int or top_k < 1:
            raise ValueError('top_k must be a positive integer')
        if not np.isfinite(threshold) or not (threshold == -1 or 0 <= threshold <= 1):
            raise ValueError('threshold must be -1 (disabled) or within [0, 1]')
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
            raise ValueError('GraspGenX requires at least four finite metric XYZ object points')
        from .diagnostics import save_npz
        self.last_trace = None

        def observe(poses, scores, processed_points, source_ids=None):
            raw = poses.detach().cpu().numpy().copy()
            raw[:, 3, :] = [0., 0., 0., 1.]
            confidence = scores.detach().cpu().numpy().copy()
            ids = np.arange(len(raw)) if source_ids is None else source_ids.detach().cpu().numpy().copy()
            self.last_trace = dict(poses=raw, scores=confidence, points=points,
                                  processed_points=(processed_points.detach().cpu().numpy().copy()
                                                    if processed_points is not None else np.empty((0, 3), dtype=np.float32)),
                                  source_ids=ids, threshold=np.array(threshold), top_k=np.array(top_k))
            # Keep even a zero-candidate/threshold failure reviewable.
            if trace_path is not None:
                save_npz(trace_path, **self.last_trace, selected_source_ids=np.array([], dtype=int))

        self.sampler.trace_callback = observe if trace_path is not None else None
        try:
            with torch.inference_mode():
                poses, scores = GraspGenXSampler.run_inference(points, self.sampler,
                    grasp_threshold=threshold, num_grasps=self.candidates,
                    topk_num_grasps=top_k, min_grasps=1, max_tries=1)
        finally:
            self.sampler.trace_callback = None
        if len(poses) == 0:
            raise ValueError('No GraspGenX candidate passed the confidence threshold')
        poses, scores = poses.detach().cpu().numpy(), scores.detach().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite grasp scores')
        for pose in poses:
            rigid_transform(pose)
        order = np.argsort(-scores, kind='stable')[:top_k]
        selected_poses, selected_scores = poses[order], scores[order]
        self.selected_source_ids = np.arange(len(poses))[order]
        if trace_path is not None and self.last_trace is not None:
            # Match actual returned poses, preserving top-k tie ordering exactly.
            available = set(range(len(self.last_trace['poses'])))
            selected_ids = []
            for pose, score in zip(selected_poses, selected_scores):
                match = min(available, key=lambda i: float(np.max(np.abs(self.last_trace['poses'][i]-pose)))
                            + abs(float(self.last_trace['scores'][i])-float(score)))
                if not np.allclose(self.last_trace['poses'][match], pose, atol=1e-5):
                    raise ValueError('Raw grasp trace differs from the selected inference result')
                available.remove(match)
                selected_ids.append(int(self.last_trace['source_ids'][match]))
            save_npz(trace_path, **self.last_trace, selected_source_ids=np.array(selected_ids))
            self.selected_source_ids = np.asarray(selected_ids, dtype=int)
        return selected_poses, selected_scores
