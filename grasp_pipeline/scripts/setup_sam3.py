"""Provision a SAM3 overlay without changing the cuRobo virtual environment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SAM3_COMMIT = '31cb7e624e4fe95301b1be1d4e809111593d2e45'


def run(*args):
    subprocess.run(list(map(str, args)), check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Existing SAM3 checkpoint to copy into our assets')
    parser.add_argument('--check', action='store_true', help='Check the installed environment without reinstalling')
    args = parser.parse_args()
    base = ROOT/'.venv/bin/python'
    python = ROOT/'.venv-sam3/bin/python'
    source = ROOT/'vendor/sam3'
    checkpoint = ROOT/'assets/checkpoints/sam3/sam3.pt'
    if not args.check:
        if not base.is_file():
            raise SystemExit('Set up the existing cuRobo .venv first')
        if not (source/'.git').is_dir():
            run('git', 'clone', 'https://github.com/facebookresearch/sam3.git', source)
            run('git', '-C', source, 'checkout', SAM3_COMMIT)
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != SAM3_COMMIT:
            raise SystemExit(f'SAM3 source revision differs: {commit}; expected {SAM3_COMMIT}')
        if not python.is_file():
            run(base, '-m', 'venv', ROOT/'.venv-sam3')
        purelib = subprocess.check_output([str(python), '-c', 'import sysconfig;print(sysconfig.get_paths()["purelib"])'], text=True).strip()
        shared = subprocess.check_output([str(base), '-c', 'import sysconfig;print(sysconfig.get_paths()["purelib"])'], text=True).strip()
        Path(purelib, 'curobo_torch_runtime.pth').write_text(shared+'\n')
        constraints = ROOT/'config/sam3-constraints.txt'
        run(python, '-m', 'pip', 'install', '--no-deps', 'torchvision==0.24.1',
            '--index-url', 'https://download.pytorch.org/whl/cu130')
        run(python, '-m', 'pip', 'install', '-c', constraints, 'setuptools==80.9.0',
            '-e', source, 'einops', 'pycocotools', 'psutil')
        if args.checkpoint and args.checkpoint.resolve() != checkpoint.resolve():
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.checkpoint, checkpoint)
    if not python.is_file() or not checkpoint.is_file():
        raise SystemExit('SAM3 environment or checkpoint missing; pass --checkpoint PATH')
    run(python, '-m', 'pip', 'check')
    probe = '''import json,torch,torchvision
from torchvision.ops import nms
from sam3.model_builder import build_sam3_image_model
b=torch.tensor([[0.,0.,1.,1.]],device='cuda')
assert nms(b,torch.ones(1,device='cuda'),.5).tolist()==[0]
print(json.dumps(dict(torch=torch.__version__,torchvision=torchvision.__version__,gpu=torch.cuda.get_device_name(0))))'''
    report = json.loads(subprocess.check_output([str(python), '-B', '-c', probe], text=True))
    with checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    report.update(source_commit=SAM3_COMMIT, checkpoint=str(checkpoint), checkpoint_sha256=digest,
                  python=str(python), shared_torch_environment=str(base), isolation='separate subprocess and package overlay')
    (ROOT/'assets/sam3-environment.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
