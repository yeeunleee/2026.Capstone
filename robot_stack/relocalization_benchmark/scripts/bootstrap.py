from pathlib import Path
import subprocess,requests,json,time
R=Path(__file__).resolve().parents[1];python=str(R.parent/'slam_benchmark/.venv/bin/python')
for name,url in [('CricaVPR','https://github.com/Lu-Feng/CricaVPR.git'),('EfficientLoFTR','https://github.com/zju3dv/EfficientLoFTR.git')]:
 path=R/'vendor'/name
 if not path.exists():subprocess.run(['git','clone','--depth','1',url,str(path)],check=True)
 print('REPO',name,subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip(),flush=True)
subprocess.run([python,'-m','pip','install','--disable-pip-version-check','--no-deps','--target',str(R/'deps'),'einops==0.8.1','yacs==0.1.8','loguru==0.7.3','gdown==5.2.0'],check=True)
url='https://github.com/Lu-Feng/CricaVPR/releases/download/v1.0/CricaVPR.pth';target=R/'models/CricaVPR.pth'
if not target.exists():
 with requests.get(url,stream=True,timeout=(15,60)) as response:
  response.raise_for_status();total=0;last=time.monotonic()
  with target.with_suffix('.part').open('wb') as out:
   for chunk in response.iter_content(1024*1024):
    out.write(chunk);total+=len(chunk)
    if time.monotonic()-last>15:print('DOWNLOAD_CRICA_MB',round(total/1e6),flush=True);last=time.monotonic()
 target.with_suffix('.part').replace(target)
print('CRICA_READY_MB',round(target.stat().st_size/1e6),flush=True)
r=requests.get('https://huggingface.co/api/models/zju-community/efficientloftr/tree/main',timeout=20);r.raise_for_status();print('EFFICIENT_HF_FILES',[(x.get('path'),x.get('size')) for x in r.json()],flush=True)
