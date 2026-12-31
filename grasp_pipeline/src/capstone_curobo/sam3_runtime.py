"""Isolate SAM3 dependencies and CUDA lifetime from cuRobo/GraspGenX."""
from __future__ import annotations

import json
import os
from pathlib import Path
import selectors
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OBJECT_CONFIDENCE = .05


class Sam3Session:
    def __init__(self, rgb, out: Path, *, retain_outputs=True):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.process = None
        self.log = None
        self.sequence = 0
        self.retain_outputs = retain_outputs
        python = Path(os.environ.get('CAPSTONE_SAM3_PYTHON', ROOT/'.venv-sam3/bin/python'))
        checkpoint = Path(os.environ.get('CAPSTONE_SAM3_CHECKPOINT', ROOT/'assets/checkpoints/sam3/sam3.pt'))
        if not python.is_file() or not checkpoint.is_file():
            raise ValueError('SAM3 환경/가중치가 없습니다. scripts/setup_sam3.py로 설정하세요.')
        image = self.out/'sam3-input.npy'
        np.save(image, rgb, allow_pickle=False)
        self.log = (self.out/'sam3-worker.log').open('w')
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        env['PYTHONUNBUFFERED'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        try:
            self.process = subprocess.Popen([str(python), '-u',
                str(Path(__file__).with_name('sam3_worker.py')), '--image', str(image.resolve()),
                '--checkpoint', str(checkpoint.resolve())], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self.log, text=True, env=env)
            self.info = self.receive(timeout=180.)
            if self.info.get('event') != 'ready':
                raise ValueError('SAM3 worker did not finish initialization')
            (self.out/'sam3-runtime.json').write_text(json.dumps(dict(self.info,
                python=str(python), checkpoint=str(checkpoint)), indent=2)+'\n')
        except BaseException:
            self.close()
            raise

    def receive(self, timeout):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(timeout):
                raise ValueError(f'SAM3 응답 시간 초과. {self.out / "sam3-worker.log"} 확인')
        line = self.process.stdout.readline()
        if not line:
            raise ValueError(f'SAM3 실행 실패. {self.out / "sam3-worker.log"} 확인')
        reply = json.loads(line)
        if 'error' in reply:
            raise ValueError(reply['error'])
        return reply

    def predict(self, x, y):
        self.sequence += 1
        output = self.out/f'sam3-mask-{self.sequence:03}.npz'
        self.process.stdin.write(json.dumps(dict(point=[x, y], output=str(output.resolve())))+'\n')
        self.process.stdin.flush()
        reply = self.receive(timeout=90.)
        with np.load(output, allow_pickle=False) as data:
            return data['mask'].copy(), dict(reply, mask_file=str(output))

    def set_image(self, rgb):
        """Replace the image while keeping the model and CUDA context loaded."""
        image = self.out/'sam3-input.npy'
        temporary = self.out/'sam3-input.tmp.npy'
        np.save(temporary, rgb, allow_pickle=False)
        temporary.replace(image)
        self.process.stdin.write(json.dumps(dict(image=str(image.resolve())))+'\n')
        self.process.stdin.flush()
        return self.receive(timeout=90.)

    def reset_image(self):
        """Release image embeddings without unloading model weights."""
        self.process.stdin.write('{"reset": true}\n')
        self.process.stdin.flush()
        response = self.receive(timeout=90.)
        if response.get('event') != 'reset':
            raise ValueError('SAM3 did not acknowledge image reset')
        return response

    def predict_text(self, prompt, *, confidence=DEFAULT_OBJECT_CONFIDENCE,
                     diagnostic_confidence=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('SAM3 text prompt must not be empty')
        if not np.isfinite(confidence) or not 0 < confidence < 1:
            raise ValueError('Object confidence must be within (0, 1)')
        floor = min(.05, float(confidence)) if diagnostic_confidence is None else diagnostic_confidence
        if not np.isfinite(floor) or not 0 < floor <= confidence:
            raise ValueError('Diagnostic confidence must be positive and no higher than selection confidence')
        self.sequence += 1
        suffix = f'{self.sequence:03}' if self.retain_outputs else 'latest'
        output = self.out/f'sam3-objects-{suffix}.npz'
        self.process.stdin.write(json.dumps(dict(prompt=prompt.strip(), confidence=float(confidence),
                                                diagnostic_confidence=float(floor),
                                                output=str(output.resolve())))+'\n')
        self.process.stdin.flush()
        reply = self.receive(timeout=90.)
        with np.load(output, allow_pickle=False) as data:
            return (data['masks'].copy(), data['scores'].copy(),
                    dict(reply, mask_file=str(output)))

    def close(self):
        if self.process is not None:
            try:
                if self.process.poll() is None:
                    self.process.stdin.write('{"close": true}\n')
                    self.process.stdin.flush()
                    self.process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            finally:
                self.process.stdin.close()
                self.process.stdout.close()
        if self.log is not None:
            self.log.close()
