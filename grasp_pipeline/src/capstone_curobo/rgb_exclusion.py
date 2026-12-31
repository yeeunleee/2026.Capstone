"""Serial-specific, fixed RGB self masks for target selection, never collision-map erasure."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


CONFIG = Path(__file__).resolve().parents[2]/'config/realsense_rgb_exclusion.json'


@dataclass
class RgbExclusion:
    mask: np.ndarray
    report: dict
    reject_fraction: float = .5

    @staticmethod
    def applies_to(serial, *, config_path=CONFIG):
        return str(serial) == json.loads(Path(config_path).read_text())['camera_serial']

    @classmethod
    def for_camera(cls, shape, serial=None, *, config_path=CONFIG):
        source = Path(config_path)
        content = source.read_bytes()
        settings = json.loads(content)
        height, width = map(int, shape)
        mask = np.zeros((height, width), np.uint8)
        report = dict(config=str(source), sha256=hashlib.sha256(content).hexdigest(),
                      camera_serial=serial, reference_size=settings['reference_size'],
                      image_size=[width, height], enabled=str(serial) == settings['camera_serial'])
        if not report['enabled']:
            report.update(excluded_pixels=0, regions=[])
            return cls(mask.astype(bool), report)
        reference_width, reference_height = settings['reference_size']
        if width*reference_height != height*reference_width:
            raise ValueError('Fixed RealSense RGB mask requires the calibrated 4:3 image; '
                             f'got {width}x{height}. Recalibrate the mask before selecting objects.')
        scale = width/reference_width
        for region in settings['regions']:
            polygon = np.asarray(region['polygon'], float)
            if (polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
                    or not np.isfinite(polygon).all() or np.any(polygon < 0)
                    or np.any(polygon[:, 0] >= reference_width) or np.any(polygon[:, 1] >= reference_height)):
                raise ValueError('Invalid fixed RGB exclusion polygon')
            points = np.rint(polygon*scale).astype(np.int32)
            cv2.fillPoly(mask, [points], 1)
        margin = int(np.ceil(float(settings['margin_px'])*scale))
        fraction = float(settings['reject_overlap_fraction'])
        if margin < 0 or not 0 < fraction <= 1:
            raise ValueError('Invalid fixed RGB exclusion margin or overlap fraction')
        if margin:
            mask = cv2.dilate(mask, np.ones((2*margin+1, 2*margin+1), np.uint8))
        report.update(excluded_pixels=int(mask.sum()), margin_px=margin,
                      reject_overlap_fraction=fraction, regions=[r['name'] for r in settings['regions']])
        return cls(mask.astype(bool), report, fraction)

    def input_rgb(self, rgb):
        image = rgb.copy()
        image[self.mask] = 0
        return image

    def filter_masks(self, masks):
        masks = np.asarray(masks)
        if masks.dtype != bool or masks.ndim != 3 or masks.shape[1:] != self.mask.shape:
            raise ValueError('RGB exclusion requires boolean masks matching the captured image')
        original = masks.sum(axis=(1, 2))
        overlap = (masks & self.mask).sum(axis=(1, 2))
        rejected = (overlap > 0) & (overlap >= original*self.reject_fraction)
        filtered = masks & ~self.mask
        # Robot-dominated proposals can contain background speckles outside the
        # silhouette. Never turn those speckles into a new grasp target.
        filtered[rejected] = False
        return filtered, dict(original_pixels=original, excluded_pixels=overlap, rejected=rejected)

    def overlay(self, rgb):
        image = rgb.copy()
        if self.mask.any():
            image[self.mask] = (.35*image[self.mask]+.65*np.array([85, 85, 100])).astype(np.uint8)
            contours, _ = cv2.findContours(self.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, (255, 95, 105), 1)
        return image

    def publish(self, out, rgb, *, depth_mask=None):
        from .diagnostics import atomic_json, save_npz
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        report = dict(self.report)
        arrays = dict(rgb_mask=self.mask)
        if depth_mask is not None:
            arrays['depth_mask'] = depth_mask
            report['excluded_depth_pixels'] = int(depth_mask.sum())
        save_npz(out/'rgb-exclusion.npz', **arrays)
        atomic_json(out/'rgb-exclusion.json', report)
        for name, image in [('rgb-exclusion.png', self.mask.astype(np.uint8)*255),
                            ('rgb-exclusion-overlay.png', self.overlay(rgb)[:, :, ::-1])]:
            ok, encoded = cv2.imencode('.png', image)
            if not ok:
                raise ValueError('Could not encode fixed RGB exclusion')
            temporary = out/(name+'.tmp')
            temporary.write_bytes(encoded.tobytes())
            temporary.replace(out/name)
