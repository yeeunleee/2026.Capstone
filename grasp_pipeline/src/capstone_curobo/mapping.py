"""Real cuRobo TSDF/ESDF mapping; semantic classification is outside this module."""
from __future__ import annotations
from pathlib import Path
import json
import time
import numpy as np
from .frames import DepthFrame


class SceneMapper:
    def __init__(self, frame: DepthFrame, *, extent=(1.2, 1.2, 1.2), center=(.3, 0, .2),
                 voxel_m=.005, esdf_m=.02):
        import torch
        from curobo.perception import Mapper, MapperCfg
        frame.validate()
        self.world_frame = frame.meta['world_frame']
        self.shape = frame.depth_m.shape
        self._torch = torch
        self.config = MapperCfg(extent_meters_xyz=tuple(extent), voxel_size=voxel_m,
            esdf_voxel_size=esdf_m, grid_center=torch.tensor(center, device='cuda', dtype=torch.float32),
            truncation_distance=voxel_m*6, minimum_tsdf_weight=.1,
            depth_minimum_distance=.15, depth_maximum_distance=1.5,
            image_height=self.shape[0], image_width=self.shape[1], num_cameras=1,
            color_grid_size=1, enable_static=False)
        self.mapper = Mapper(self.config)
        self.rgb = torch.zeros((1, *self.shape, 3), device='cuda', dtype=torch.uint8)
        self.count = 0
        self.masked_pixels = 0
        self.integration_s = []

    def integrate(self, frame: DepthFrame, excluded: np.ndarray | None = None) -> None:
        from curobo.types import CameraObservation, Pose
        frame.validate()
        if frame.depth_m.shape != self.shape or frame.meta['world_frame'] != self.world_frame:
            raise ValueError("Cannot fuse frames with different image shapes or world frames")
        depth = frame.depth_m.copy()
        if excluded is not None:
            if excluded.dtype != bool or excluded.shape != self.shape:
                raise ValueError("Exclusion mask must match native depth pixels")
            depth[excluded] = 0
            self.masked_pixels += int(excluded.sum())
        t = self._torch
        obs = CameraObservation(name=f'frame_{self.count}', rgb_image=self.rgb,
            depth_image=t.as_tensor(depth, device='cuda').unsqueeze(0),
            intrinsics=t.as_tensor(frame.intrinsics, device='cuda').unsqueeze(0),
            pose=Pose.from_matrix(t.as_tensor(frame.T_world_depth, device='cuda')))
        t.cuda.synchronize()
        started = time.perf_counter()
        self.mapper.integrate(camera_observation=obs)
        t.cuda.synchronize()
        self.integration_s.append(time.perf_counter()-started)
        self.count += 1

    def esdf(self):
        if not self.count:
            raise ValueError("Integrate an observation before building the ESDF")
        return self.mapper.compute_esdf()

    def surface(self) -> np.ndarray:
        voxels = self.mapper.extract_occupied_voxels(surface_only=True, max_points=200_000)
        return voxels.centers.detach().cpu().numpy().copy()

    def reset(self) -> None:
        """Rebuild a target-specific map from the unchanged observation."""
        self.mapper.reset()
        self.count = self.masked_pixels = 0
        self.integration_s.clear()

    def save(self, out: Path, *, save_tsdf=True, robot_masked_pixels=None) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        grid = self.esdf()
        points = self.surface()
        feature = grid.feature_tensor.detach().cpu().numpy().copy()
        if not len(points) or not np.isfinite(points).all() or not np.isfinite(feature).all():
            raise ValueError('Mapper produced empty or nonfinite geometry')
        np.savez_compressed(out/'map.npz', surface_points=points, esdf=feature,
                            grid_pose=np.asarray(grid.pose), grid_dims=np.asarray(grid.dims),
                            voxel_m=grid.voxel_size, world_frame=self.world_frame)
        if save_tsdf:
            self.mapper.save_blocks(out/'tsdf.pt')
        report = {"backend": "curobo.Mapper", "world_frame": self.world_frame,
                  "frames": self.count, "surface_points": len(points),
                  "tsdf_voxel_m": self.config.voxel_size, "esdf_voxel_m": grid.voxel_size,
                  "memory_mb": self.mapper.memory_usage_mb(),
                  "masked_robot_pixels": self.masked_pixels if robot_masked_pixels is None else robot_masked_pixels,
                  "integration_s": self.integration_s,
                  "excluded_pixels": self.masked_pixels,
                  "grid_extent_m": list(self.config.extent_meters_xyz),
                  "grid_center_m": self.config.grid_center.detach().cpu().tolist(),
                  "unobserved_space": "not certified free; map alone does not authorize robot execution"}
        (out/'map.json').write_text(json.dumps(report, indent=2))
        header = f'ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n'
        with (out/'surface.ply').open('w') as stream:
            stream.write(header)
            np.savetxt(stream, points, fmt='%.6f')
        return report
