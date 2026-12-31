"""Build a TensorRT FP16 engine from the prepared vocabulary model (config/detection.yaml: model, image_size).

GPU heavy (tactic timing): run once after the vocabulary changes, with nothing else on the GPU if the supply is weak.
detection.launch.py uses the engine only while its manifest matches the current model file, size and classes.
"""
import hashlib, json, shutil
from pathlib import Path
import yaml
from ultralytics import YOLO, YOLOWorld

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / 'config/detection.yaml').read_text())
src = ROOT / 'models' / cfg['model']; size = int(cfg['image_size'])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
out = Path(YOLOWorld(str(src)).export(format='engine', half=True, imgsz=size, device=0, workspace=2))
dst = ROOT / 'models' / f'{src.stem}-{size}.engine'
shutil.move(str(out), str(dst))
names = YOLO(str(dst), task='detect').names
names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
if names != list(cfg['classes']): raise SystemExit(f'engine vocabulary {names} differs from config')
manifest = {'source_model': cfg['model'], 'source_sha256': sha(src), 'image_size': size, 'half': True, 'classes': names}
dst.with_suffix('.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps({'engine': dst.name, **manifest}))
