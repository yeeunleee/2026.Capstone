"""Prepare offline YOLO-World text embeddings. No ROS or robot control."""
from pathlib import Path
import argparse,functools,hashlib,json
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from target_vocabulary import normalize
p=argparse.ArgumentParser();p.add_argument('--folder',required=True,type=Path);p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();ROOT=a.root.resolve();folder=a.folder.resolve()
sys.path.insert(0,str(ROOT))
if not folder.is_relative_to(ROOT/'runs/web-targets'):raise ValueError('Invalid preparation directory')
classes=normalize(json.loads((folder/'request.json').read_text())['classes'])
base=ROOT/'models/yolov8s-worldv2.pt';checkpoint=ROOT/'.cache/clip/ViT-B-32.pt'
base_hash=hashlib.sha256(base.read_bytes()).hexdigest();clip_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert base_hash=='9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792','Base model checksum mismatch'
assert clip_hash=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af','CLIP checksum mismatch'
import clip
from ultralytics import YOLOWorld
model=YOLOWorld(str(base)).to('cuda:0')
with patch('clip.load',functools.partial(clip.load,download_root=str(checkpoint.parent))):model.model.set_classes(classes,cache_clip_model=False)
model.model.names=classes
assert not getattr(model.model,'clip_model',None)
model.save(str(folder/'prepared.pt'))
saved=YOLOWorld(str(folder/'prepared.pt'));names=saved.names
names=[names[k] for k in sorted(names)] if isinstance(names,dict) else list(names)
assert names==classes,'Saved vocabulary mismatch'
manifest={'classes':classes,'base_model_sha256':base_hash,'clip_sha256':clip_hash,'model_sha256':hashlib.sha256((folder/'prepared.pt').read_bytes()).hexdigest(),'runtime_clip_required':False}
(folder/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({'prepared':True,'classes':classes}))
