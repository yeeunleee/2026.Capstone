"""Hand-eye display helpers. These never authorize planning or execution."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .geometry import points_in, pose_error, transform


def cloud_comparison(reference, current, overlap_m=.03):
    """Unregistered nearest-neighbour residuals; not absolute calibration accuracy.

    Limit summaries to points within the overlap gate so changing fields of view
    do not dominate. Report coverage too: a small residual alone proves nothing.
    No ICP or other alignment is fitted.
    """
    reference,current=np.asarray(reference,float),np.asarray(current,float)
    if len(reference)<50 or len(current)<50:
        return {"available":False,"reason":"Need at least 50 valid points in both clouds"}
    distance=cKDTree(reference).query(current)[0]
    overlap=distance<=overlap_m
    result={"available":bool(overlap.any()),"overlap_gate_mm":overlap_m*1000,
            "overlap_percent":float(overlap.mean()*100),"alignment_fitted":False}
    if overlap.any():
        residual=distance[overlap]*1000
        result.update(median_mm=float(np.median(residual)),p95_mm=float(np.percentile(residual,95)))
    return result


def inspection_handeye(path, model, serial):
    record = json.loads(Path(path).read_text())
    if record.get("units") != "m_rad" or record.get("model_sha256") != model.digest:
        raise ValueError("Hand-eye units/robot model mismatch")
    if record.get("camera_serial") != serial or record.get("camera_frame") != "color_optical":
        raise ValueError("Hand-eye camera serial/frame mismatch")
    if record.get("synthetic", False):
        raise ValueError("Synthetic hand-eye cannot display real camera registration")
    return transform(record["T_E_C"]), record.get("verified") is True


def marker_observation(snapshot, marker_id=582, size_m=.08):
    if not hasattr(cv2, "aruco"):
        raise ValueError("OpenCV ArUco module is required for marker inspection")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    gray = cv2.cvtColor(snapshot.rgb, cv2.COLOR_RGB2GRAY)
    if hasattr(cv2.aruco, "ArucoDetector"):
        corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(gray)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
    if ids is None or marker_id not in ids:
        raise ValueError(f"Marker ID {marker_id} is not visible")
    index = list(ids.ravel()).index(marker_id)
    uv = corners[index].reshape(4, 2).astype(float)
    intr = snapshot.meta["color_intrinsics"]
    k = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1.]])
    coeff = np.array(intr["coeffs"], float)
    distortion = intr["model"].lower()
    if np.any(coeff) and not ("brown_conrady" in distortion and "inverse" not in distortion and "modified" not in distortion):
        raise ValueError("Marker inspection needs undistorted or Brown-Conrady color images")
    norm = cv2.undistortPoints(uv[:, None, :], k, coeff).reshape(4, 2)
    half = size_m / 2
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    ok, rvec, tvec = cv2.solvePnP(obj, norm, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2, 0] <= 0:
        raise ValueError("Marker pose solve failed")
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    projected, _ = cv2.projectPoints(obj, rvec, tvec, np.eye(3), None)
    error = np.sqrt(np.mean(np.sum(((projected.reshape(4, 2) - norm) * [intr["fx"], intr["fy"]]) ** 2, axis=1)))
    rgb = snapshot.rgb.copy()
    cv2.aruco.drawDetectedMarkers(rgb, [corners[index]], np.array([[marker_id]], np.int32))
    return {"T_C_marker": transform(t), "reprojection_px": float(error), "rgb": rgb}


def square_lines(t, size_m=.08, dashed=False):
    h = size_m / 2
    corners = points_in(t, [[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    lines = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        if dashed:
            for u in np.arange(0., 1., .2):
                lines.extend([a + (b - a) * u, a + (b - a) * (u + .1)])
        else:
            lines.extend([a, b])
    return np.asarray(lines).tolist()


def camera_lines(t, intr):
    z = .14
    w, h = intr["width"], intr["height"]
    corners = np.array([[(u - intr["ppx"]) * z / intr["fx"], (v - intr["ppy"]) * z / intr["fy"], z]
                        for u, v in ((0, 0), (w, 0), (w, h), (0, h))])
    points = []
    for i in range(4):
        points.extend([[0, 0, 0], corners[i], corners[i], corners[(i + 1) % 4]])
    return points_in(t, points).tolist()


class MarkerInspection:
    def __init__(self):
        self.reference = None
        self.current = None
        self.history = []

    def update(self, T_B_C, observation, stationary):
        self.current = transform(T_B_C) @ transform(observation["T_C_marker"])
        if self.reference is None and stationary:
            self.reference = self.current.copy()
        self.history.append(self.current[:3, 3].tolist())
        self.history = self.history[-150:]
        delta = pose_error(self.reference, self.current) if self.reference is not None else (None, None)
        return {"visible": True, "marker_id": 582, "marker_size_m": .08,
                "position_base_m": self.current[:3, 3].tolist(), "T_B_marker": self.current.tolist(),
                "current_lines": square_lines(self.current),
                "reference_lines": square_lines(self.reference, dashed=True) if self.reference is not None else [],
                "delta_line": [self.reference[:3, 3].tolist(), self.current[:3, 3].tolist()] if self.reference is not None else [],
                "translation_mm": delta[0] * 1000 if delta[0] is not None else None,
                "rotation_deg": float(np.rad2deg(delta[1])) if delta[1] is not None else None,
                "reprojection_px": observation["reprojection_px"], "history": self.history,
                "reference_available": self.reference is not None}

    def reset(self):
        if self.current is None:
            raise ValueError("Visible marker is required to set a reference")
        self.reference = self.current.copy()
        self.history = []
