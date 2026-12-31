"""Explicit, revision-pinned downloads of upstream model assets."""
from pathlib import Path
import hashlib
import json
import urllib.request

MODEL_REVISION = '7c834043c11a11417e31d6d5ea9355801e40a2c1'
GRIPPER_REVISION = '19a03c00d19aeaf052d0f6801f0041982d676e8a'
EXPECTED_SHA256 = {
    'release/gen/config.yaml': '16aedbdc23441a1db818261b865f55bd71451d6224fc514615e0d1ab744b7dcb',
    'release/gen/epoch_736.pth': '8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44',
    'release/dis/config.yaml': '43cf8ea0ade67d938040bde0df318b3f4c9c19e4f88d97052dc175df2c28c8e7',
    'release/dis/epoch_1056.pth': 'cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e',
    'piper_hand.json': '949bdba4553ea1434665cbf602ad936373978f217e28dc172d2085d1b3c7699a',
}


def download_assets(root: Path) -> dict:
    targets = [(f'https://huggingface.co/adithyamurali/GraspGenXModel/resolve/{MODEL_REVISION}/{name}', root/'checkpoints'/name)
               for name in ('release/gen/config.yaml', 'release/gen/epoch_736.pth',
                            'release/dis/config.yaml', 'release/dis/epoch_1056.pth')]
    targets.append((f'https://huggingface.co/datasets/adithyamurali/gripper_descriptions/resolve/{GRIPPER_REVISION}/gripper_descriptions/assets/x_grippers/piper_hand/config.json', root/'piper_hand.json'))
    records = []
    for url, dest in targets:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            print(f'Downloading {dest.name}', flush=True)
            part = dest.with_suffix(dest.suffix+'.part')
            with urllib.request.urlopen(url, timeout=90) as response, part.open('wb') as output:
                while chunk := response.read(1024*1024):
                    output.write(chunk)
            part.replace(dest)
        with dest.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        name = str(dest.relative_to(root/'checkpoints')) if dest.is_relative_to(root/'checkpoints') else dest.name
        if digest != EXPECTED_SHA256[name]:
            raise ValueError(f'Checksum mismatch for {dest}; remove the incomplete file and fetch again')
        records.append({'url': url, 'path': str(dest), 'bytes': dest.stat().st_size, 'sha256': digest})
    manifest = {'model_revision': MODEL_REVISION, 'gripper_revision': GRIPPER_REVISION, 'files': records}
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
