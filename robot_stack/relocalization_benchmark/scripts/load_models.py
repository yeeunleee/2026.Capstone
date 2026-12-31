from pathlib import Path
import sys,json,torch,time,hashlib
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'deps'),str(R/'vendor/CricaVPR')];torch.set_num_threads(2)
from network import CricaVPRNet
print('LOADING_CRICA',flush=True);net=CricaVPRNet();checkpoint=torch.load(R/'models/CricaVPR.pth',map_location='cpu',weights_only=False);state=checkpoint['model_state_dict'];net.load_state_dict({k.removeprefix('module.'):v for k,v in state.items()},strict=True);net=net.eval().cuda()
with torch.inference_mode():out=net(torch.zeros(1,3,224,224,device='cuda'))
print('CRICA_SHAPE',list(out.shape),flush=True)
from transformers import AutoModelForKeypointMatching
print('LOADING_EFFICIENT',flush=True);e=AutoModelForKeypointMatching.from_pretrained('zju-community/efficientloftr',cache_dir=R/'models/hf').eval().cuda();print('EFFICIENT_MODEL',type(e).__name__,flush=True)
(R/'models/ready.json').write_text(json.dumps({'crica_weights_sha256':hashlib.sha256((R/'models/CricaVPR.pth').read_bytes()).hexdigest(),'efficient_loader':'Transformers 4.57.1; zju-community/efficientloftr; official repo endorsed HF release','torch':torch.__version__}))
