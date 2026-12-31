"""Keep only the newest N private map copies in slam_stack/maps/.sessions.

Each Nav2 / web localization start copies the saved map so RTAB-Map can never modify the master
(the catalog stores its SHA-256). Those copies were never removed. This deletes old copies, but
never a protected path (the copy just created, the one in nav2_baseline/runs/session.json) or a
file that any process still has open.
"""
import json, os
from pathlib import Path

SIDECARS = ("-wal", "-shm", "-journal")


def _open_paths():
    paths = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        fd_dir = f"/proc/{pid}/fd"
        try:
            for fd in os.listdir(fd_dir):
                try:
                    paths.add(os.path.realpath(os.path.join(fd_dir, fd)))
                except OSError:
                    pass
        except OSError:
            pass
    return paths


def prune_sessions(folder, keep=5, protect=()):
    folder = Path(folder)
    if not folder.is_dir():
        return []
    protected = {str(Path(p).resolve()) for p in protect if p}
    manifest = folder.parent.parent.parent / "nav2_baseline/runs/session.json"
    try:
        protected.add(str(Path(json.loads(manifest.read_text())["session_database"]).resolve()))
    except (OSError, ValueError, KeyError):
        pass
    files = sorted(folder.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    busy = _open_paths()
    removed = []
    for f in files[keep:]:
        real = str(f.resolve())
        if real in protected or real in busy:
            continue
        for path in [f] + [Path(str(f) + s) for s in SIDECARS]:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        removed.append(f.name)
    return removed


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--keep", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    folder = Path(__file__).resolve().parent / "maps/.sessions"
    if a.dry_run:
        files = sorted(folder.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
        print(f"{len(files)} copies; would keep {[f.name for f in files[:a.keep]]}")
    else:
        r = prune_sessions(folder, keep=a.keep)
        print(f"removed {len(r)} copies")
