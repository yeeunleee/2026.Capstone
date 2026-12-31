"""SAM3 text instances converted to the existing native-depth object contract."""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import cv2
import numpy as np

from .diagnostics import atomic_json
from .object_cloud import observed_object_cloud
from .perception import ObjectDetectionError, support_planes
from .segmentation import RgbDepthProjection
from .sam3_runtime import DEFAULT_OBJECT_CONFIDENCE


def basket_exclusion(root: Path, yaw_deg: float) -> list[dict]:
    """Use the installed tray layout and the same measured yaw as parking.

    This only limits target selection; basket points remain collision obstacles.
    """
    source = Path(root).parent/'robot_stack/arm_default/assembly/scene.json'
    if not source.is_file():
        return []
    basket = json.loads(source.read_text())['basket']
    bounds = basket['derived_m']
    vertical = basket['piper_base_reference']['vertical_offsets_from_base_bottom_m']
    return [dict(name='installed_basket', source=str(source), yaw_deg=float(yaw_deg),
                 lower=[bounds['basket_outer_x_bounds'][0]-.02,
                        bounds['basket_outer_y_bounds'][0]-.02, vertical['basket_floor']-.03],
                 upper=[bounds['basket_outer_x_bounds'][1]+.02,
                        bounds['basket_outer_y_bounds'][1]+.02, vertical['wall_top']+.25])]


def points_in_regions(points, regions):
    result = np.zeros(len(points), bool)
    for region in regions:
        lower, upper = np.asarray(region['lower'], float), np.asarray(region['upper'], float)
        yaw = float(region.get('yaw_deg', 0.))
        if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all()
                or np.any(lower >= upper) or not np.isfinite(yaw)):
            raise ValueError('Target exclusion requires finite ordered XYZ bounds and yaw')
        angle = np.deg2rad(yaw)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        local = points @ rotation
        result |= ((local >= lower) & (local <= upper)).all(axis=1)
    return result


def _duplicate(mask, accepted):
    area = int(mask.sum())
    for other in accepted:
        intersection = int(np.count_nonzero(mask & other))
        other_area = int(other.sum())
        if intersection and (intersection/(area+other_area-intersection) >= .7
                             or intersection/min(area, other_area) >= .85):
            return True
    return False


def _save_overlay(out, rgb, objects, masks):
    overlay = rgb.copy()
    colors = [(255, 145, 30), (60, 210, 110), (75, 160, 255), (230, 90, 190)]
    for rank, obj in enumerate(objects):
        mask = masks[obj['source_index']]
        color = np.array(colors[rank % len(colors)])
        overlay[mask] = (.55*overlay[mask]+.45*color).astype(np.uint8)
        y, x = np.nonzero(mask)
        label = f"{rank+1}: {obj['distance_m']:.3f}m"
        origin = (int(np.median(x)), max(18, int(y.min())))
        cv2.putText(overlay, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
        cv2.putText(overlay, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    cv2.imwrite(str(out/'objects.png'), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def detect_prompt_objects(frame, out: Path, *, prompt='object', confidence=DEFAULT_OBJECT_CONFIDENCE, excluded=None,
                          support_z=None, max_width_m=.08, exclusion_regions=(), segmenter=None, use_runtime=False):
    """Return distance-ordered instances, support planes and rejection evidence.

    Empty is valid only after depth/workspace/support validation. An RGB object
    without usable depth or a grasp-sized cloud cannot silently finish a batch.
    """
    if frame.meta['world_frame'] not in ('base_link', 'base_link_inspection', 'synthetic_base'):
        raise ValueError('Text object selection requires a robot-base frame')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Text prompt must not be empty')
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError('Object confidence must be within (0, 1)')
    if not np.isfinite(max_width_m) or max_width_m <= 0:
        raise ValueError('Object width limit must be positive')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    projection = RgbDepthProjection(frame)
    exclusion = projection.exclusion
    exclusion.publish(out, projection.rgb, depth_mask=projection.excluded_depth)
    robot_mask = np.zeros(frame.depth_m.shape, bool) if excluded is None else np.asarray(excluded)
    if robot_mask.dtype != bool or robot_mask.shape != frame.depth_m.shape:
        raise ValueError('Robot mask must match native depth')
    robot_mask = robot_mask | projection.excluded_depth
    points, uv = frame.points(~robot_mask)
    radial = np.linalg.norm(points[:, :2], axis=1)
    workspace = ((radial >= .08) & (radial <= .85) &
                 (points[:, 2] >= -.4) & (points[:, 2] <= .8))
    outside_basket = ~points_in_regions(points, exclusion_regions)
    observed = points[workspace & outside_basket]
    details = dict(prompt=prompt.strip(), confidence=confidence, workspace_points=len(observed),
                   exclusion_regions=list(exclusion_regions), rgb_exclusion=exclusion.report,
                   rejected=[], raw_count=0)
    masks = scores = None
    visualization_ready = False
    objects = []
    try:
        if len(observed) < 200:
            raise ValueError('Too few valid depth points in the robot workspace for text selection')
        planes = support_planes(observed, support_z=support_z)
        details['support_planes'] = planes
        above, on_plane = np.zeros(len(points), bool), np.zeros(len(points), bool)
        for plane in planes:
            distance = points @ np.asarray(plane['normal'])+plane['offset']
            inside = ((points[:, :2] >= np.asarray(plane['xy_min'])-.03) &
                      (points[:, :2] <= np.asarray(plane['xy_max'])+.03)).all(1)
            above |= inside & (distance > .012) & (distance <= .25)
            on_plane |= np.abs(distance) < .012
        eligible = workspace & outside_basket & above & ~on_plane
        eligible_mask = np.zeros(frame.depth_m.shape, bool)
        pixels = uv[eligible]
        eligible_mask[pixels[:, 1], pixels[:, 0]] = True
        if segmenter is None:
            from .sam3_runtime import Sam3Session
            if use_runtime:
                from .runtime_client import Sam3ServiceSession
                factory = Sam3ServiceSession
            else:
                factory = Sam3Session
            session = factory(exclusion.input_rgb(projection.rgb), out)
            try:
                masks, scores, runtime = session.predict_text(prompt, confidence=confidence)
            finally:
                session.close()
        else:
            masks, scores, runtime = segmenter.predict_text(prompt, confidence=confidence)
        masks, scores = np.asarray(masks), np.asarray(scores)
        if (masks.dtype != bool or masks.ndim != 3 or masks.shape[1:] != projection.rgb.shape[:2]
                or scores.shape != (len(masks),) or not np.isfinite(scores).all()
                or np.any((scores < 0) | (scores > 1))):
            raise ValueError('SAM3 returned invalid instance masks or scores')
        details.update(raw_count=len(masks), runtime=runtime)
        masks, fixed = exclusion.filter_masks(masks)
        visualization_ready = True
        objects, accepted_masks = [], []
        for source_index in np.argsort(-scores, kind='stable'):
            rgb_mask = masks[source_index]
            rejection = dict(source_index=int(source_index), score=float(scores[source_index]))
            if fixed['rejected'][source_index]:
                rejection.update(reason='fixed_robot_excluded',
                    original_rgb_pixels=int(fixed['original_pixels'][source_index]),
                    excluded_rgb_pixels=int(fixed['excluded_pixels'][source_index]))
            elif not rgb_mask.any() or scores[source_index] < confidence:
                rejection['reason'] = 'empty_or_low_confidence'
            elif _duplicate(rgb_mask, accepted_masks):
                rejection['reason'] = 'duplicate'
            else:
                projected = projection.depth_mask(rgb_mask)
                native = projected & ~robot_mask
                if np.count_nonzero(projected) >= 80 and np.count_nonzero(native) < 80:
                    rejection['reason'] = 'robot_excluded'
                elif np.count_nonzero(native) < 80:
                    rejection.update(reason='insufficient_depth', blocks_completion=True)
                elif np.count_nonzero(native & eligible_mask) < 80:
                    rejection['reason'] = 'outside_workspace_support_or_basket'
                else:
                    native &= eligible_mask
                    try:
                        cloud = observed_object_cloud(frame, native, rgb_mask=rgb_mask, projection=projection)
                    except ValueError as exc:
                        rejection.update(reason='insufficient_clean_depth', error=str(exc), blocks_completion=True)
                    else:
                        xyz = cloud.points
                        _, axes = np.linalg.eigh(np.cov(xyz[:, :2], rowvar=False))
                        widths = np.diff(np.quantile(xyz[:, :2] @ axes, [.02, .98], axis=0), axis=0)[0]
                        # Whole-object width does not bound the width at a
                        # graspable part. As with clicked SAM3 masks, defer
                        # aperture feasibility to GraspGenX/gripper checks.
                        if np.max(widths) > .35 or np.ptp(xyz[:, 2]) > .25:
                            rejection.update(reason='object_too_large', blocks_completion=True)
                        else:
                            center = xyz.mean(0)
                            raw_points, pixels = frame.points(native)
                            seed = pixels[np.argmin(np.linalg.norm(raw_points-center, axis=1))].tolist()
                            objects.append(dict(mask=native, points=xyz, object_cloud=cloud,
                                box=[*pixels.min(0).tolist(), *(pixels.max(0)+1).tolist()], seed=seed,
                                source_index=int(source_index), segmentation='sam3_text',
                                sam3=dict(prompt=prompt.strip(), score=float(scores[source_index])),
                                centroid_m=center.tolist(), distance_m=float(np.linalg.norm(center)),
                                pixels=int(native.sum()), observed_width_m=float(np.min(widths))))
                            accepted_masks.append(rgb_mask)
                            continue
            details['rejected'].append(rejection)
        objects.sort(key=lambda obj: (obj['distance_m'], -obj['pixels'], obj['source_index']))
        details['candidates'] = [{k: v for k, v in obj.items() if k not in ('mask', 'points', 'object_cloud')}
                                 for obj in objects]
        np.savez_compressed(out/'prompt-masks.npz', rgb_masks=masks, scores=scores,
                            fixed_rgb_excluded=exclusion.mask,
                            depth_masks=np.asarray([obj['mask'] for obj in objects], bool).reshape(-1, *frame.depth_m.shape))
        _save_overlay(out, exclusion.overlay(projection.rgb), objects, masks)
        if not objects and any(item.get('blocks_completion') for item in details['rejected']):
            raise ValueError('Detected RGB objects remain without usable depth or grasp-sized geometry')
        return objects, planes, details
    except ValueError as exc:
        details['error'] = str(exc)
        raise ObjectDetectionError(str(exc), details) from exc
    finally:
        if visualization_ready:
            try:
                from .prompt_review import publish_prompt_review
                publish_prompt_review(out, projection.rgb, masks, scores, objects, details,
                                      exclusion=exclusion)
            except (OSError, ValueError, KeyError) as exc:
                details['visualization_error'] = str(exc)
                warnings.warn(f'Could not publish prompt visualization: {exc}')
        atomic_json(out/'prompt-detection.json', details)
