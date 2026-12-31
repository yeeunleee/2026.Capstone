"""Wrist-camera masks.

- mask(shape): user-requested lower 25% exclusion for obstacle depth only.
- mask_image_msg(msg): hides the gripper fingers from SLAM / VO / relocalization inputs, using the
  measured and dilated finger shape (config/gripper_mask_640x480.png from make_gripper_mask.py).
"""
from pathlib import Path
import numpy as np


def mask(shape):
    out = np.zeros(shape, dtype=bool)
    out[(3 * shape[0]) // 4:, :] = True
    return out


# Fallback only (used when the mask file is missing): generous bottom-left / bottom-right boxes.
# Measured static finger pixels (388 map frames): left x0-84 y407-479, right x589-639 y378-479 @640x480.
CORNER_WIDTH_RATIO = 0.25     # each side
CORNER_TOP_RATIO = 2.0 / 3.0  # boxes span from this row to the bottom
_MASK_FILE = Path(__file__).resolve().parent / "config" / "gripper_mask_640x480.png"
_mask_cache = {}


def corner_boxes(width, height):
    """[(x0, x1, y0, y1)] pixel boxes for the given image size."""
    w = int(round(width * CORNER_WIDTH_RATIO)); y0 = int(round(height * CORNER_TOP_RATIO))
    return [(0, w, y0, height), (width - w, width, y0, height)]


def gripper_mask(width, height):
    """Boolean mask (True = hide) for the given image size."""
    key = (width, height)
    if key not in _mask_cache:
        m = None
        try:
            import cv2
            img = cv2.imread(str(_MASK_FILE), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                m = cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST) > 127
        except Exception:
            m = None
        if m is None:
            m = np.zeros((height, width), bool)
            for x0, x1, y0, y1 in corner_boxes(width, height):
                m[y0:y1, x0:x1] = True
        _mask_cache[key] = m
    return _mask_cache[key]


def mask_image_msg(msg):
    """Copy of a sensor_msgs/Image with gripper pixels zeroed (black RGB / invalid depth).
    Encoding-agnostic: zeroes whole pixels through the row step."""
    import copy
    out = copy.copy(msg)
    bpp = msg.step // msg.width
    buf = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step).copy()
    view = buf[:, :msg.width * bpp].reshape(msg.height, msg.width, bpp)
    view[gripper_mask(msg.width, msg.height)] = 0
    out.data = buf.tobytes()
    return out
