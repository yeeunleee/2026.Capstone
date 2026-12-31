"""One-time text embedding; saved detector runs without the CLIP encoder."""
import functools, hashlib, json, os
from pathlib import Path
from unittest.mock import patch
import yaml
import clip
from ultralytics import YOLOWorld

root=Path(__file__).parent
cfg=yaml.safe_load((root/'config/detection.yaml').read_text())
checkpoint=root/'.cache/clip/ViT-B-32.pt'
expected='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==expected, 'CLIP checksum mismatch'
model=YOLOWorld(str(root/'models/yolov8s-worldv2.pt')).to('cuda:0')
loader=functools.partial(clip.load, download_root=str(checkpoint.parent))
with patch('clip.load', loader):
    model.model.set_classes(cfg['classes'], cache_clip_model=False)
model.model.names=cfg['classes']
assert not getattr(model.model,'clip_model',None)
model.save(str(root/'models'/cfg['model']))
manifest={'classes':cfg['classes'], 'base_model_sha256':hashlib.sha256((root/'models/yolov8s-worldv2.pt').read_bytes()).hexdigest(),
          'model_sha256':hashlib.sha256((root/'models'/cfg['model']).read_bytes()).hexdigest(),
          'clip_sha256':expected, 'runtime_clip_required':False}
(root/'models/manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
