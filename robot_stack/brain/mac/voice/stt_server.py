"""Speech-to-text server for the robot voice front end (runs on the 4090 server).

POST /transcribe?language=ko   body: raw 16 kHz mono int16 PCM   headers: X-Token, optional X-Prompt (url-encoded vocabulary)
  -> {"text": ..., "seconds": ..., "model": ...}
GET /health -> {"ok": true, "model": ...}
usage: python stt_server.py --host 0.0.0.0 --port 8771 [--model large-v3-turbo]   (token: ./.stt_token, created if missing)
Needs: pip install faster-whisper   (CUDA, float16)
"""
import argparse, json, secrets, time, urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel

HERE = Path(__file__).resolve().parent
TOKEN_FILE = HERE / ".stt_token"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="0.0.0.0"); ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--model", default="large-v3-turbo"); ap.add_argument("--device", default="cuda"); ap.add_argument("--compute", default="float16")
    ap.add_argument("--token-file", type=Path, default=TOKEN_FILE)
    ap.add_argument("--cpu-threads", type=int, default=0)
    ap.add_argument("--vad", action="store_true", help="discard silent recordings before decoding")
    a = ap.parse_args()
    if not a.token_file.exists():
        a.token_file.touch(mode=0o600, exist_ok=False)
        a.token_file.write_text(secrets.token_urlsafe(24))
    token = a.token_file.read_text().strip()
    model = WhisperModel(a.model, device=a.device, compute_type=a.compute, cpu_threads=a.cpu_threads)
    model.transcribe(np.zeros(16000, np.float32), language="ko")          # warm up (CUDA kernels)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def reply(self, code, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path.startswith("/health"): return self.reply(200, dict(ok=True, model=a.model))
            self.reply(404, dict(error="not found"))
        def do_POST(self):
            u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
            if not secrets.compare_digest(self.headers.get("X-Token", ""), token): return self.reply(401, dict(error="token required"))
            if u.path != "/transcribe": return self.reply(404, dict(error="not found"))
            n = int(self.headers.get("Content-Length", "0") or 0)
            if not 0 < n <= 16000 * 2 * 30 or n % 2: return self.reply(400, dict(error="expected 16-bit PCM up to 30 s"))
            pcm = np.frombuffer(self.rfile.read(n), "<i2").astype(np.float32) / 32768.0
            t0 = time.time()
            segs, _ = model.transcribe(pcm, language=(q.get("language") or ["ko"])[0], beam_size=1, temperature=0.0, condition_on_previous_text=False,
                                       initial_prompt=urllib.parse.unquote(self.headers.get("X-Prompt", "")) or None, vad_filter=a.vad)
            text = "".join(s.text for s in segs).strip()
            self.reply(200, dict(text=text, seconds=round(time.time() - t0, 3), model=a.model))

    print(f"STT server on {a.host}:{a.port} model={a.model} ({a.device}/{a.compute})", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
