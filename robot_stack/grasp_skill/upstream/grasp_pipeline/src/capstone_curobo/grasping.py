"""GraspGenX integration. Returned poses refer to the model's gripper BASE."""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
from .frames import rigid_transform


class GraspGenerator:
    def __init__(self, assets: Path, *, fast=False, candidates=100):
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

    def generate(self, points: np.ndarray, *, top_k=20, threshold=.7) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from graspgenx.grasp_server import GraspGenXSampler
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100 or not np.isfinite(points).all():
            raise ValueError('GraspGenX requires at least 100 finite metric XYZ object points')
        with torch.inference_mode():
            poses, scores = GraspGenXSampler.run_inference(points, self.sampler,
                grasp_threshold=threshold, num_grasps=self.candidates,
                topk_num_grasps=top_k, min_grasps=1, max_tries=1)
        if len(poses) == 0:
            raise ValueError('No GraspGenX candidate passed the confidence threshold')
        poses, scores = poses.detach().cpu().numpy(), scores.detach().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite grasp scores')
        for pose in poses:
            rigid_transform(pose)
        order = np.argsort(scores)[::-1][:top_k]
        return poses[order], scores[order]
