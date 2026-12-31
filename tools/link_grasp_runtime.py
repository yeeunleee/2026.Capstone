"""Connect provisioned dependencies to the archived grasp runtime without copying them."""

from pathlib import Path
import os


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / 'robot_stack/grasp_skill/upstream'
CORE = ROOT / 'grasp_pipeline'
MOBILE = ROOT / 'piper_realsense'

LINKS = {
    SNAPSHOT / 'grasp_pipeline/.venv': CORE / '.venv',
    SNAPSHOT / 'grasp_pipeline/vendor': CORE / 'vendor',
    SNAPSHOT / 'grasp_pipeline/assets/checkpoints': CORE / 'assets/checkpoints',
    SNAPSHOT / 'piper_realsense/vendor': MOBILE / 'vendor',
    SNAPSHOT / 'piper_realsense/config': MOBILE / 'config',
    ROOT / 'robot_stack/arm_default/execution_vendor/pyAgxArm': MOBILE / 'vendor/pyAgxArm/pyAgxArm',
}


def main():
    ready = True
    for link, target in LINKS.items():
        if not target.exists():
            print(f'준비 필요: {target.relative_to(ROOT)}')
            ready = False
            continue
        if link.is_symlink() and link.resolve() == target.resolve():
            continue
        if link.exists() or link.is_symlink():
            print(f'기존 경로 확인 필요: {link.relative_to(ROOT)}')
            ready = False
            continue

        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(os.path.relpath(target, start=link.parent), target_is_directory=True)
        print(f'연결됨: {link.relative_to(ROOT)}')
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
