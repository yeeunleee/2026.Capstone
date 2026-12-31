"""Reserve the sole chassis-output transport across manual/Nav2 launch lifetimes."""
import fcntl, os
from pathlib import Path

def reserve(root):
    runs=Path(root)/'runs';runs.mkdir(exist_ok=True)
    handle=(runs/'transport-owner.lock').open('a')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close();raise ValueError('다른 주행 또는 수동 조종 연결이 차체를 사용 중입니다. 해당 연결을 먼저 끄세요.')
    os.set_inheritable(handle.fileno(),True)
    return handle
