"""Explicit-serial RGB-D capture and a loopback-only Rerun preview.

This module deliberately does not import Piper or LeRobot and never resets or
updates a camera.  It can be used while the arm is powered off.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Any, Callable
from urllib.parse import quote


@dataclass(frozen=True)
class CameraSettings:
    serial: str = "REPLACE_WITH_DEVICE_SERIAL"
    model: str = "Intel RealSense D435"
    width: int = 640
    height: int = 480
    fps: int = 30
    warmup_s: float = 2.0
    duration_s: float | None = 30.0
    minimum_fps_ratio: float = 0.9
    preview_hz: float = 10.0
    host: str = "127.0.0.1"
    web_port: int = 9090
    grpc_port: int = 9876

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "CameraSettings":
        known = {key: value for key, value in values.items() if key in cls.__dataclass_fields__}
        # TOML numeric serials are easy to enter accidentally; keep selection exact.
        if "serial" in known:
            known["serial"] = str(known["serial"])
        settings = cls(**known)
        settings.validate()
        return settings

    def validate(self) -> None:
        if not self.serial or not self.model:
            raise ValueError("camera.serial and camera.model must both be explicit")
        if any(type(value) is not int or value <= 0 for value in (self.width, self.height, self.fps)):
            raise ValueError("Camera width, height and FPS must be positive integers")
        numbers = (self.warmup_s, self.minimum_fps_ratio, self.preview_hz)
        if any(not math.isfinite(float(value)) for value in numbers):
            raise ValueError("Camera timing values must be finite")
        if self.warmup_s < 0 or not 0 < self.minimum_fps_ratio <= 1 or self.preview_hz <= 0:
            raise ValueError("Invalid warmup, minimum FPS ratio or preview frequency")
        if self.duration_s is not None and (
            not math.isfinite(self.duration_s) or self.duration_s <= 0
        ):
            raise ValueError("Capture duration must be positive and finite")
        if self.host != "127.0.0.1":
            raise ValueError("The preview host must be 127.0.0.1; use SSH port forwarding remotely")
        if any(type(port) is not int or not 1 <= port <= 65535 for port in (self.web_port, self.grpc_port)):
            raise ValueError("Viewer ports must be in 1..65535")
        if self.web_port == self.grpc_port:
            raise ValueError("Web and gRPC ports must differ")


@dataclass
class StreamStats:
    count: int = 0
    unique_frames: int = 0
    highest_number: int | None = None
    frameset_reuses: int = 0
    frame_drops: int = 0
    duplicate_frames: int = 0
    frame_regressions: int = 0
    timestamp_regressions: int = 0
    invalid_timestamps: int = 0
    last_number: int | None = None
    last_timestamp_ms: float | None = None
    first_arrival_s: float | None = None
    last_arrival_s: float | None = None
    timestamp_domain: str | None = None

    def add(self, number: int, timestamp_ms: float, arrival_s: float, domain: str) -> None:
        # librealsense composites may carry the most recent frame from a slower
        # stream again.  An identical ID AND timestamp is a frameset reuse, not a
        # new camera frame or a backwards timestamp.  Keep it visible without
        # inflating unique FPS.  A stalled stream still fails the FPS check.
        if number == self.last_number and timestamp_ms == self.last_timestamp_ms:
            self.count += 1
            self.frameset_reuses += 1
            self.last_arrival_s = arrival_s
            return
        if self.highest_number is None or number > self.highest_number:
            self.unique_frames += 1
            self.highest_number = number
        if self.last_number is not None:
            if number == self.last_number:
                self.duplicate_frames += 1
            elif number < self.last_number:
                self.frame_regressions += 1
            else:
                self.frame_drops += max(0, number - self.last_number - 1)
        if not math.isfinite(timestamp_ms):
            self.invalid_timestamps += 1
        elif self.last_timestamp_ms is not None and timestamp_ms <= self.last_timestamp_ms:
            self.timestamp_regressions += 1
        self.count += 1
        self.last_number = number
        if math.isfinite(timestamp_ms):
            self.last_timestamp_ms = timestamp_ms
        if self.first_arrival_s is None:
            self.first_arrival_s = arrival_s
        self.last_arrival_s = arrival_s
        self.timestamp_domain = domain

    def summary(self, elapsed_s: float, expected_fps: int, minimum_ratio: float) -> dict[str, Any]:
        fps = self.unique_frames / elapsed_s if elapsed_s > 0 else 0.0
        expected_count = self.unique_frames + self.frame_drops
        result = dict(vars(self))
        result.update(
            fps=round(fps, 3),
            drop_ratio=round(self.frame_drops / expected_count, 6) if expected_count else 0.0,
            passed=bool(
                self.unique_frames >= 2
                and fps >= expected_fps * minimum_ratio
                and self.duplicate_frames == 0
                and self.frame_regressions == 0
                and self.timestamp_regressions == 0
                and self.invalid_timestamps == 0
                and self.frame_drops / max(1, expected_count) <= 0.01
            ),
        )
        return result


def validate_intrinsics(intrinsics: Any, width: int, height: int) -> dict[str, Any]:
    values = {key: getattr(intrinsics, key) for key in ("width", "height", "fx", "fy", "ppx", "ppy")}
    values["coeffs"] = list(intrinsics.coeffs)
    values["model"] = str(intrinsics.model)
    numeric = [values[key] for key in ("fx", "fy", "ppx", "ppy")] + values["coeffs"]
    if any(not math.isfinite(float(value)) for value in numeric):
        raise RuntimeError("Camera returned non-finite calibration values")
    if values["width"] != width or values["height"] != height or values["fx"] <= 0 or values["fy"] <= 0:
        raise RuntimeError("Camera calibration does not match the selected stream")
    return values


def _device_metadata(rs: Any, dev: Any) -> dict[str, Any]:
    result = {}
    for key in ("name", "serial_number", "firmware_version", "usb_type_descriptor", "physical_port"):
        option = getattr(rs.camera_info, key)
        result[key] = dev.get_info(option) if dev.supports(option) else None
    return result


def _selected_device(rs: Any, context: Any, settings: CameraSettings) -> Any:
    for dev in context.query_devices():
        if dev.get_info(rs.camera_info.serial_number) == settings.serial:
            actual = dev.get_info(rs.camera_info.name)
            if actual != settings.model:
                raise RuntimeError(f"Serial {settings.serial} is {actual!r}, expected {settings.model!r}")
            return dev
    raise RuntimeError(f"RealSense serial {settings.serial} is not connected or accessible to this account")


class RerunPreview:
    """Use the Rerun CLI because its Python serve_* APIs cannot bind loopback."""

    def __init__(self, settings: CameraSettings, output_dir: Path) -> None:
        self.settings = settings
        self.output_dir = output_dir
        self.process: subprocess.Popen | None = None
        self.log_file: Any = None
        self.rr: Any = None
        self.last_log_s = -math.inf

    def start(self) -> None:
        import rerun as rr
        import rerun.blueprint as rrb

        self.rr = rr
        # Refuse existing listeners rather than accidentally feeding somebody
        # else's viewer or connecting to a process we do not own.
        probes = []
        try:
            for port in (self.settings.web_port, self.settings.grpc_port):
                probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                probes.append(probe)
                probe.bind((self.settings.host, port))
        finally:
            for probe in probes:
                probe.close()
        self.log_file = (self.output_dir / "viewer.log").open("w", encoding="utf-8")
        command = [
            sys.executable, "-m", "rerun", "--serve-web", "--bind", self.settings.host,
            "--port", str(self.settings.grpc_port), "--web-viewer-port", str(self.settings.web_port),
            "--server-memory-limit", "256MiB",
        ]
        self.process = subprocess.Popen(
            command, stdout=self.log_file, stderr=subprocess.STDOUT,
            env={**os.environ, "RERUN_ANALYTICS_ENABLED": "false"}, start_new_session=True,
        )
        deadline = time.monotonic() + 15
        ready = False
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"Rerun viewer exited; see {self.output_dir / 'viewer.log'}")
            try:
                with socket.create_connection((self.settings.host, self.settings.grpc_port), timeout=0.2):
                    pass
                with socket.create_connection((self.settings.host, self.settings.web_port), timeout=0.2):
                    pass
                ready = True
                break
            except OSError:
                time.sleep(0.1)
        if not ready:
            raise RuntimeError("Rerun viewer startup timed out")
        uri = f"rerun+http://127.0.0.1:{self.settings.grpc_port}/proxy"
        rr.init("capstone_wrist", spawn=False)
        rr.connect_grpc(
            uri,
            default_blueprint=rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Spatial2DView(origin="wrist/rgb", name="Wrist RGB"),
                    rrb.Spatial2DView(origin="wrist/depth", name="Wrist depth"),
                ),
                collapse_panels=True,
            ),
        )
        url = f"http://127.0.0.1:{self.settings.web_port}/?url={quote(uri, safe='')}"
        print(f"Preview: {url}", flush=True)
        print(f"SSH/VS Code: forward BOTH ports {self.settings.web_port} and {self.settings.grpc_port}.", flush=True)

    def log(self, rgb: Any, depth: Any, scale: float, sequence: int, now: float) -> None:
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError("The preview server exited during capture")
        if now - self.last_log_s < 1 / self.settings.preview_hz:
            return
        self.last_log_s = now
        self.rr.set_time("frame", sequence=sequence)
        self.rr.log("wrist/rgb", self.rr.Image(rgb))
        self.rr.log("wrist/depth", self.rr.DepthImage(depth, meter=1 / scale))

    def close(self) -> None:
        try:
            if self.rr is not None:
                self.rr.disconnect()
        finally:
            if self.process is not None:
                # ``python -m rerun`` is a launcher which owns another process.
                # Kill only the new process group we created, including that
                # executable, even if the launcher has already exited.
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.process.wait(timeout=5)
            if self.log_file is not None:
                self.log_file.close()


def capture_session(
    rs: Any,
    settings: CameraSettings,
    result: dict[str, Any],
    output_dir: Path,
    on_frame: Callable[[Any, Any, float, int, float], None] | None = None,
) -> None:
    """Fill result even when capture raises; always stop only our pipeline."""
    import numpy as np
    from PIL import Image

    settings.validate()
    result.update(passed=False, errors=[], timeouts=0, interrupted=False)
    color_stats, depth_stats = StreamStats(), StreamStats()
    valid_fraction_sum = 0.0
    rgb_mean_sum = 0.0
    rgb_mean_max = 0.0
    image_count = 0
    last_rgb = last_depth = None
    measure_start: float | None = None
    pipeline = None
    start_attempted = False
    try:
        context = rs.context({"inherit": False})
        dev = _selected_device(rs, context, settings)
        result["device"] = _device_metadata(rs, dev)
        pipeline = rs.pipeline(context)
        config = rs.config()
        config.enable_device(settings.serial)
        config.enable_stream(rs.stream.color, settings.width, settings.height, rs.format.rgb8, settings.fps)
        config.enable_stream(rs.stream.depth, settings.width, settings.height, rs.format.z16, settings.fps)
        start_attempted = True
        profile = pipeline.start(config)
        result["profiles"] = {}
        for name in ("color", "depth"):
            stream = profile.get_stream(getattr(rs.stream, name)).as_video_stream_profile()
            intrinsics = validate_intrinsics(stream.get_intrinsics(), settings.width, settings.height)
            if stream.fps() != settings.fps:
                raise RuntimeError(f"Unexpected {name} FPS {stream.fps()}, requested {settings.fps}")
            result["profiles"][name] = {"fps": stream.fps(), "format": str(stream.format()), "intrinsics": intrinsics}
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        if not math.isfinite(depth_scale) or depth_scale <= 0:
            raise RuntimeError("Invalid camera depth scale")
        result["depth_scale_m"] = depth_scale
        started = time.monotonic()
        measure_start = started + settings.warmup_s
        end = measure_start + settings.duration_s if settings.duration_s is not None else math.inf
        consecutive_timeouts = 0
        print(f"Capturing {settings.model} [{settings.serial}] RGB+depth {settings.width}x{settings.height}@{settings.fps}; warmup {settings.warmup_s:g}s", flush=True)
        while time.monotonic() < end:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=2000)
            except RuntimeError as exc:
                if "Frame didn't arrive" not in str(exc) and "timeout" not in str(exc).lower():
                    raise
                result["timeouts"] += 1
                consecutive_timeouts += 1
                if consecutive_timeouts >= 3:
                    raise RuntimeError("Three consecutive RGB-D frame timeouts") from exc
                continue
            consecutive_timeouts = 0
            now = time.monotonic()
            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color or not depth:
                raise RuntimeError("A frameset is missing color or depth")
            rgb = np.asanyarray(color.get_data())
            raw_depth = np.asanyarray(depth.get_data())
            if rgb.shape != (settings.height, settings.width, 3) or raw_depth.shape != (settings.height, settings.width):
                raise RuntimeError("Unexpected RGB-D dimensions")
            if rgb.dtype != np.uint8 or raw_depth.dtype != np.uint16:
                raise RuntimeError("Unexpected RGB-D pixel types")
            if now < measure_start:
                # Warm up the viewer's first Arrow/image serialization during
                # camera stabilization instead of delaying measured frames.
                if on_frame is not None:
                    on_frame(rgb, raw_depth, depth_scale, 0, now)
                continue
            for stat, frame in ((color_stats, color), (depth_stats, depth)):
                stat.add(frame.get_frame_number(), frame.get_timestamp(), now, str(frame.get_frame_timestamp_domain()))
            valid_fraction_sum += float(np.count_nonzero(raw_depth) / raw_depth.size)
            rgb_mean = float(rgb.mean())
            rgb_mean_sum += rgb_mean
            rgb_mean_max = max(rgb_mean_max, rgb_mean)
            image_count += 1
            last_rgb, last_depth = rgb.copy(), raw_depth.copy()
            if on_frame is not None:
                on_frame(rgb, raw_depth, depth_scale, color_stats.count, now)
    except KeyboardInterrupt:
        result["interrupted"] = True
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        finished = time.monotonic()
        if pipeline is not None and start_attempted:
            try:
                pipeline.stop()
            except Exception as exc:
                result["errors"].append(f"Pipeline stop: {type(exc).__name__}: {exc}")
        elapsed = max(0.0, finished - measure_start) if measure_start is not None else 0.0
        result["measured_duration_s"] = round(elapsed, 3)
        result["color"] = color_stats.summary(elapsed, settings.fps, settings.minimum_fps_ratio)
        result["depth"] = depth_stats.summary(elapsed, settings.fps, settings.minimum_fps_ratio)
        result["depth_valid_fraction_mean"] = valid_fraction_sum / image_count if image_count else 0.0
        result["rgb_mean_intensity"] = rgb_mean_sum / image_count if image_count else None
        result["rgb_looks_black"] = bool(image_count and rgb_mean_max < 2.0)
        if last_rgb is not None and last_depth is not None:
            try:
                Image.fromarray(last_rgb).save(output_dir / "rgb.png")
                Image.fromarray(last_depth).save(output_dir / "depth.png")
                result["snapshots"] = {"rgb": str(output_dir / "rgb.png"), "depth_raw_16bit": str(output_dir / "depth.png")}
            except Exception as exc:
                result["errors"].append(f"Snapshots: {type(exc).__name__}: {exc}")
        result["passed"] = bool(
            not result["errors"]
            and (not result["interrupted"] or settings.duration_s is None)
            and result["timeouts"] == 0
            and result["color"]["passed"]
            and result["depth"]["passed"]
            and result["depth_valid_fraction_mean"] > 0
            and not result["rgb_looks_black"]
        )


def preview_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serial-specific wrist RGB-D preview and frame diagnostics")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--headless", action="store_true", help="Diagnose frames without starting a viewer")
    parser.add_argument("--duration", type=float, help="Measurement seconds after warmup; preview otherwise runs until Ctrl-C")
    parser.add_argument("--fps", type=int, help="Explicit requested FPS; no automatic fallback")
    parser.add_argument("--output-dir", type=Path, help="Directory for result.json, RGB and raw depth PNG")
    parser.add_argument("--reopen", action="store_true", help="Reopen the device and verify two more seconds of frames")
    args = parser.parse_args(argv)
    report: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": False, "errors": [], "sessions": [],
    }
    output_dir = args.output_dir
    preview = None
    try:
        from .config import load_config

        config = load_config(args.config)
        settings = CameraSettings.from_dict(config.get("camera", {}))
        duration = args.duration if args.duration is not None else (settings.duration_s if args.headless else None)
        settings = replace(settings, duration_s=duration, fps=settings.fps if args.fps is None else args.fps)
        settings.validate()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        if output_dir is None:
            output_dir = Path(config.get("paths", {}).get("log_dir", "logs")) / f"wrist-{stamp}"
        output_dir = output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        report["settings"] = vars(settings)
        report["output_dir"] = str(output_dir)
        import pyrealsense2 as rs

        if not args.headless:
            preview = RerunPreview(settings, output_dir)
            preview.start()
        session: dict[str, Any] = {"kind": "primary"}
        report["sessions"].append(session)
        capture_session(rs, settings, session, output_dir, preview.log if preview is not None else None)
        if args.reopen and session["passed"]:
            reopened_dir = output_dir / "reopen"
            reopened_dir.mkdir(exist_ok=True)
            reopened: dict[str, Any] = {"kind": "reopen"}
            report["sessions"].append(reopened)
            capture_session(rs, replace(settings, warmup_s=1, duration_s=2), reopened, reopened_dir)
        report["passed"] = bool(report["sessions"] and all(s["passed"] for s in report["sessions"]))
    except KeyboardInterrupt:
        report["errors"].append("Interrupted during setup")
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        if preview is not None:
            try:
                preview.close()
            except Exception as exc:
                report["errors"].append(f"Viewer cleanup: {type(exc).__name__}: {exc}")
        report["passed"] = bool(report["passed"] and not report["errors"])
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if output_dir is None:
            output_dir = Path("logs") / f"wrist-error-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            result_file = output_dir / "result.json"
            result_file.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"{'PASS' if report['passed'] else 'FAIL'}: {result_file}", flush=True)
        except Exception as exc:
            report["passed"] = False
            print(f"Could not save camera report: {exc}", file=sys.stderr)
        for error in report["errors"]:
            print(error, file=sys.stderr)
        for session in report["sessions"]:
            for error in session.get("errors", []):
                print(error, file=sys.stderr)
            if "color" in session:
                print(f"{session['kind']}: RGB {session['color']['fps']:.2f} FPS, depth {session['depth']['fps']:.2f} FPS, timeouts {session['timeouts']}", flush=True)
                if not session["passed"] and not session.get("errors"):
                    print("Frame health check failed; inspect FPS, drops, timestamps and depth validity in result.json.", file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(preview_main())
