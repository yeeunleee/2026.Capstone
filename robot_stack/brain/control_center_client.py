"""Authenticated client for the robot's local control-center HTTP API."""

import http.cookiejar
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError


DEFAULT_CONTROL_CENTER_URL = "http://127.0.0.1:8080"
NAV = Path(__file__).resolve().parent.parent


class ControlCenter:
    def __init__(self, base=DEFAULT_CONTROL_CENTER_URL, sim=False):
        self.base = base.rstrip("/")
        self.code = "" if sim else (NAV / "control_center/.access-code").read_text().strip()
        self.lock = threading.Lock()
        self._open()

    def _open(self):
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self._req("POST", "/api/login", {"code": self.code}, retry=False)

    def _req(self, method, path, data=None, retry=True, timeout=6):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(
            self.base + path,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.lock:
                return json.load(self.op.open(req, timeout=timeout))
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and retry:
                self._open()
                return self._req(method, path, data, retry=False, timeout=timeout)
            try:
                message = json.load(exc).get("error", str(exc))
            except Exception:
                message = str(exc)
            raise ToolError(message) from None
        except urllib.error.URLError as exc:
            raise ToolError(f"control center unreachable: {exc.reason}") from None

    def get(self, path):
        return self._req("GET", path)

    def post(self, path, data):
        return self._req("POST", path, data)

    def raw(self, path, timeout=4, retry=True):
        """GET returning bytes (camera JPEG)."""
        try:
            with self.lock:
                return self.op.open(urllib.request.Request(self.base + path), timeout=timeout).read()
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and retry:
                self._open(); return self.raw(path, timeout, retry=False)
            raise
