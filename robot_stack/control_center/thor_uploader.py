import argparse
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Optional, Tuple

import requests

BASE_DIR = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env", override=True)
except ImportError:
    pass


DEFAULT_SERVER_URL = os.getenv("PUBLIC_BASE_URL", "https://lost.daeyangai-autoservice.xyz/").rstrip("/")
DEFAULT_API_KEY = os.getenv("ROBOT_API_KEY", "")
DEFAULT_QUEUE_DIR = str(BASE_DIR / "pending_uploads")


def crop_with_padding(frame_bgr, bbox: Tuple[int, int, int, int], pad_ratio: float = 0.15):
    """
    파지 직전 OpenCV 프레임(BGR)에서 객체 영역을 여백 포함 크롭.
    bbox: (x1, y1, x2, y2)
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = int(bw * pad_ratio)
    pad_y = int(bh * pad_ratio)

    nx1 = max(0, int(x1) - pad_x)
    ny1 = max(0, int(y1) - pad_y)
    nx2 = min(w, int(x2) + pad_x)
    ny2 = min(h, int(y2) + pad_y)
    return frame_bgr[ny1:ny2, nx1:nx2]


class ThorUploader:
    def __init__(
        self,
        server_url: str = DEFAULT_SERVER_URL,
        api_key: str = DEFAULT_API_KEY,
        queue_dir: str = DEFAULT_QUEUE_DIR,
        timeout: float = 10.0,
    ):
        self.endpoint = f"{server_url.rstrip('/')}/items"
        self.api_key = api_key
        self.queue_dir = Path(queue_dir)
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

    def _headers(self) -> dict:
        return {
            "X-API-Key": self.api_key,
            "ngrok-skip-browser-warning": "true",
        }

    def _post_file(self, image_path: Path, location: str) -> bool:
        if not self.api_key:
            print("[ThorUploader] ROBOT_API_KEY가 비어 있습니다.")
            return False

        try:
            with image_path.open("rb") as f:
                files = {"image": (image_path.name, f, "image/jpeg")}
                data = {"location": location}
                res = requests.post(
                    self.endpoint,
                    headers=self._headers(),
                    files=files,
                    data=data,
                    timeout=self.timeout,
                )
            if res.status_code in (200, 202):
                print(f"[ThorUploader] 전송 성공 ({res.status_code}): {image_path.name}")
                return True

            print(f"[ThorUploader] 서버 응답 오류 ({res.status_code}): {res.text}")
            return False
        except requests.RequestException as e:
            print(f"[ThorUploader] 네트워크/타임아웃 오류: {e}")
            return False

    def _enqueue(self, image_path: Path, location: str) -> Path:
        item_uuid = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
        ext = image_path.suffix.lower() or ".jpg"
        queued_img = self.queue_dir / f"{item_uuid}{ext}"
        queued_meta = self.queue_dir / f"{item_uuid}.json"

        shutil.copy2(image_path, queued_img)
        meta = {
            "image_file": queued_img.name,
            "location": location,
        }
        queued_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        print(f"[ThorUploader] 로컬 큐 임시 저장 완료 -> {queued_meta.name}")
        return queued_meta

    def upload_file(self, image_path: str, location: str = "4층 복도") -> bool:
        """
        적재 성공 직후 호출.
        전송 성공 시 True, 실패(Wi-Fi 음영 구역 등) 시 로컬 큐에 저장 후 False 반환.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"이미지 파일이 없습니다: {image_path}")

        with self._lock:
            if self._post_file(path, location):
                return True
            self._enqueue(path, location)
            return False

    def upload_crop_frame(
        self,
        frame_bgr,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        location: str = "4층 복도",
        pad_ratio: float = 0.15,
    ) -> bool:
        """
        로봇 카메라 OpenCV 프레임(BGR)을 받아 필요 시 크롭 후 전송.
        파지 직전에 프레임을 보관해 두었다가, 적재 성공 직후 이 함수를 호출하면 됨.
        """
        import cv2

        target = crop_with_padding(frame_bgr, bbox, pad_ratio) if bbox is not None else frame_bgr
        tmp_path = self.queue_dir / f"tmp_{uuid.uuid4().hex[:8]}.jpg"
        cv2.imwrite(str(tmp_path), target, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        try:
            return self.upload_file(str(tmp_path), location=location)
        finally:
            tmp_path.unlink(missing_ok=True)

    def flush_pending(self) -> int:
        """로컬 큐에 쌓인 미전송 항목을 순차 재전송. 성공 건수 반환."""
        sent_count = 0
        with self._lock:
            meta_files = sorted(self.queue_dir.glob("*.json"))
            for meta_path in meta_files:
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    img_path = self.queue_dir / meta["image_file"]
                    if not img_path.exists():
                        meta_path.unlink(missing_ok=True)
                        continue

                    ok = self._post_file(img_path, meta["location"])
                    if ok:
                        img_path.unlink(missing_ok=True)
                        meta_path.unlink(missing_ok=True)
                        sent_count += 1
                    else:
                        # 네트워크가 여전히 끊겨 있으면 이번 사이클 중단
                        break
                except Exception as e:
                    print(f"[ThorUploader] 큐 처리 중 예외 ({meta_path.name}): {e}")
        return sent_count

    def start_retry_worker(self, interval: float = 15.0):
        """백그라운드에서 주기적으로 로컬 큐 재전송 시도."""
        if self._worker and self._worker.is_alive():
            return

        self._stop_event.clear()

        def _loop():
            while not self._stop_event.wait(interval):
                if any(self.queue_dir.glob("*.json")):
                    self.flush_pending()

        self._worker = threading.Thread(target=_loop, daemon=True)
        self._worker.start()

    def stop_retry_worker(self):
        self._stop_event.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jetson Thor 분실물 업로더 테스트")
    parser.add_argument("image", nargs="?", help="업로드할 이미지 파일 경로")
    parser.add_argument("--location", default="4층 복도", help="발견 위치")
    parser.add_argument("--flush", action="store_true", help="로컬 큐에 쌓인 항목 재전송")
    args = parser.parse_args()

    uploader = ThorUploader()

    if args.flush:
        count = uploader.flush_pending()
        print(f"재전송 완료: {count}건")
    elif args.image:
        uploader.upload_file(args.image, location=args.location)
    else:
        parser.print_help()
