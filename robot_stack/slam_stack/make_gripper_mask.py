"""Build the SLAM-input gripper mask from saved map frames.

The gripper is rigidly attached to the wrist camera, so its pixels barely change across frames while
the scene does. Pixels that stay dark and static (low temporal std) in the lower half are the fingers;
the result is filled, dilated by --dilate pixels and saved as config/gripper_mask_640x480.png
(255 = masked). Re-run if the camera or gripper is remounted.
"""
import argparse, sqlite3
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--dilate", type=int, default=50)
p.add_argument("--maps", nargs="*", default=["map-20261116-212646-b400f93ee7ec.db", "map-20261113-163248-7c55ab521f6a.db"])
p.add_argument("--every", type=int, default=8)
a = p.parse_args()
frames = []
for name in a.maps:
    db = sqlite3.connect((ROOT / "maps" / name).as_uri() + "?mode=ro", uri=True)
    for (im,) in list(db.execute("select image from Data where image is not null"))[::a.every]:
        g = cv2.imdecode(np.frombuffer(im, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is not None and g.shape == (480, 640): frames.append(g.astype(np.float32))
S = np.stack(frames)
static = (S.std(0) < 18) & (S.mean(0) < 90)
static[:240] = False                                     # fingers are in the lower half only
static = cv2.morphologyEx(static.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
n, labels, stats, _ = cv2.connectedComponentsWithStats(static)
keep = np.zeros_like(static)
for i in range(1, n):
    if stats[i, cv2.CC_STAT_AREA] >= 500: keep[labels == i] = 1   # drop specks
hull = np.zeros_like(keep)
for c in cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
    cv2.fillPoly(hull, [cv2.convexHull(c)], 1)
k = 2 * a.dilate + 1
mask = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
out = ROOT / "config" / "gripper_mask_640x480.png"
cv2.imwrite(str(out), (mask * 255).astype(np.uint8))
print(f"{len(frames)} frames, finger pixels {int(keep.sum())}, dilate {a.dilate}px -> masked {mask.mean():.1%} of image -> {out}")
