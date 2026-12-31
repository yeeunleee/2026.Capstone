"""Operator-console GPU clock cap. Read-only telemetry + fixed presets through the root helper.

Not persistent on purpose (shared board): a reboot restores the power mode's default clock. The helper keeps
who/when in /run (tmpfs) so other users can see an active cap. Install: control_center/system/install-gpu-cap.bash.
"""
from pathlib import Path
import hashlib, json, subprocess

HELPER = '/usr/local/sbin/navigation-gpu-cap'
NODE = Path('/sys/class/devfreq/gpu-gpc-0')
STATE = Path('/run/navigation-gpu-cap.json')
RUNTIME_CEILING_HZ = 693_000_000
PRESETS = [('off', '제한 없음'), ('balanced', '균형 1206'), ('eco', '절전 1008'), ('low', '810'), ('runtime', '모델 693')]


class GpuCap:
    def __init__(self, node=NODE, state=STATE, helper=HELPER, run=subprocess.run):
        self.node, self.state, self.helper, self.run = Path(node), Path(state), helper, run

    def max_hz(self):
        return int((self.node / 'max_freq').read_text())

    def prepare_runtime_ceiling(self, by):
        if self.max_hz() > RUNTIME_CEILING_HZ:
            self.request('runtime', by)
            if self.max_hz() > RUNTIME_CEILING_HZ:
                raise ValueError('GPU 상한이 693 MHz 이하로 설정되지 않았습니다.')

    def snapshot(self):
        try:
            mhz = lambda name: int((self.node / name).read_text()) // 1_000_000
            max_mhz, cur_mhz = mhz('max_freq'), mhz('cur_freq')
        except (OSError, ValueError):
            return {'available': False, 'message': 'GPU 클럭 정보를 읽을 수 없습니다.'}
        saved = None
        try:
            saved = json.loads(self.state.read_text())
        except (OSError, ValueError):
            pass
        preset = saved['preset'] if saved else 'off'
        external = bool(saved) and int(saved.get('target_hz', 0)) // 1_000_000 != max_mhz
        return {'available': True, 'preset': preset, 'max_mhz': max_mhz, 'cur_mhz': cur_mhz,
                'original_mhz': int(saved['original_hz']) // 1_000_000 if saved else max_mhz,
                'set_at': saved.get('set_at') if saved else None, 'by': saved.get('by') if saved else None,
                'external_change': external, 'helper_installed': Path(self.helper).exists(),
                'presets': [{'id': k, 'label': v} for k, v in PRESETS],
                'note': '재부팅하면 자동으로 해제됩니다(전원 모드 기본값). 공용 보드이니 사용 후 해제해 주세요.'}

    def request(self, preset, by):
        if preset not in dict(PRESETS):
            raise ValueError('GPU 상한 값 오류')
        if not Path(self.helper).exists():
            raise ValueError('GPU 상한 도우미 설치 필요 · 관리자가 control_center/system/install-gpu-cap.bash를 sudo로 실행하세요.')
        tag = hashlib.sha256(str(by).encode()).hexdigest()[:6]          # short session tag, never the session id itself
        result = self.run(['/usr/bin/sudo', '-n', self.helper, preset, 'web-' + tag], text=True, capture_output=True, timeout=6)
        if result.returncode:
            error = (result.stderr or result.stdout).strip()
            if preset == 'runtime' and (error.startswith('Only ') or 'a password is required' in error):
                raise ValueError('693 MHz 웹 설정에는 GPU 도우미 갱신이 필요합니다. 관리자 터미널에서 control_center/system/install-gpu-cap.bash를 sudo로 실행하세요.')
            raise ValueError('GPU 상한 변경 실패: ' + error[-240:])
        return {'ok': True, 'gpu_cap': self.snapshot()}
