"""SocketCAN discovery by USB identity; never rely on the canN enumeration order."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from collections.abc import Iterator


class HardwareError(RuntimeError):
    pass


def find_adapter(serial: str, sysfs: Path = Path('/sys/class/net')) -> str:
    if not re.fullmatch(r'[A-Za-z0-9_-]{4,128}', serial):
        raise HardwareError('Invalid USB-CAN serial in configuration')
    matches = []
    for interface in sysfs.iterdir():
        try:
            if (interface / 'type').read_text().strip() != '280':
                continue
            device = (interface / 'device').resolve(strict=True)
            for parent in (device, *device.parents):
                identity = parent / 'serial'
                if identity.is_file() and identity.read_text().strip() == serial:
                    matches.append(interface.name)
                    break
        except (OSError, RuntimeError):
            continue
    if len(matches) != 1:
        raise HardwareError(f'Expected one USB-CAN adapter with serial {serial}; found {matches}')
    return matches[0]


def link_status(interface: str) -> dict:
    result = subprocess.run(['ip', '-json', '-details', 'link', 'show', 'dev', interface],
                            check=True, capture_output=True, text=True)
    records = json.loads(result.stdout)
    if len(records) != 1 or records[0].get('link_type') != 'can':
        raise HardwareError(f'{interface} is not a CAN interface')
    return records[0]


def require_link(interface: str, bitrate: int = 1_000_000) -> dict:
    status = link_status(interface)
    data = status.get('linkinfo', {}).get('info_data', {})
    actual = data.get('bittiming', {}).get('bitrate')
    if 'UP' not in status.get('flags', []):
        raise HardwareError(f'{interface} is DOWN. Run piper-can-up in the yelee terminal first.')
    if actual != bitrate or data.get('state') in ('BUS-OFF', 'STOPPED') or status.get('txqlen') != 64:
        raise HardwareError(f'{interface} has unexpected bitrate/state/queue: {actual}/{data.get("state")}/{status.get("txqlen")}')
    return status


@contextlib.contextmanager
def adapter_lock(serial: str) -> Iterator[None]:
    """One cooperating process across local users, with an identity-specific lock."""
    if not re.fullmatch(r'[A-Za-z0-9_-]{4,128}', serial):
        raise HardwareError('Invalid USB-CAN serial')
    path = Path(tempfile.gettempdir()) / f'capstone-piper-{serial}.lock'
    try:
        # Linux flock permits exclusive locks on a read-only descriptor. Opening
        # existing files without O_CREAT also respects protected_regular on /tmp.
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDONLY | os.O_NOFOLLOW, 0o644)
                os.fchmod(fd, 0o644)
            except FileExistsError:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except PermissionError as exc:
        raise HardwareError(f'Cannot open adapter lock {path}; check its owner before use') from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise HardwareError('Adapter lock must be a regular file')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise HardwareError('Another capstone Piper process is using this adapter') from exc
        yield
    finally:
        os.close(fd)


def configure_link(interface: str, bitrate: int, queue: int, *, reconfigure: bool = False) -> dict:
    if bitrate != 1_000_000 or queue != 64:
        raise HardwareError('This Piper profile requires bitrate=1000000 and tx_queue_len=64')
    status = link_status(interface)
    if 'UP' in status.get('flags', []):
        data = status.get('linkinfo', {}).get('info_data', {})
        correct = (data.get('bittiming', {}).get('bitrate') == bitrate
                   and status.get('txqlen') == queue
                   and data.get('state') not in ('BUS-OFF', 'STOPPED'))
        if correct:
            return status
        if not reconfigure:
            raise HardwareError('CAN is already UP with another configuration; inspect users, then pass --reconfigure')
    prefix = [] if os.geteuid() == 0 else ['sudo']
    def ip(*args: str) -> None:
        subprocess.run([*prefix, 'ip', 'link', 'set', 'dev', interface, *args], check=True)
    if 'UP' in status.get('flags', []):
        ip('down')
    ip('type', 'can', 'bitrate', str(bitrate))
    ip('txqueuelen', str(queue))
    ip('up')
    return require_link(interface, bitrate)


def can_up_main() -> int:
    parser = argparse.ArgumentParser(description='Bring up only the configured Piper USB-CAN adapter (no motor commands)')
    parser.add_argument('--config')
    parser.add_argument('--reconfigure', action='store_true', help='Permit down/up if the identified adapter is already UP with another setup')
    args = parser.parse_args()
    try:
        from .config import load_config
        config = load_config(args.config)['piper']
        with adapter_lock(config['adapter_serial']):
            interface = find_adapter(config['adapter_serial'])
            status = configure_link(interface, config.get('bitrate', 1_000_000),
                                    config.get('tx_queue_len', 64), reconfigure=args.reconfigure)
        print(json.dumps({'ok': True, 'adapter_serial': config['adapter_serial'], 'interface': interface, 'link': status}, indent=2))
        return 0
    except (HardwareError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}, indent=2))
        return 1


if __name__ == '__main__':
    raise SystemExit(can_up_main())
