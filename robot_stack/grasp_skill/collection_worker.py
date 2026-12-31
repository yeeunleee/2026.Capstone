"""Hardware-free prepare; explicit collect uses the existing original pick/drop.

Invoked only by collection_worker.bash in the original grasp_pipeline environment.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

CORE = Path(__file__).resolve().parents[2] / 'grasp_pipeline'
sys.path.insert(0, str(CORE / 'src'))


def profile_record():
    from capstone_curobo.profiles import active_profile
    p = active_profile(CORE)
    return p, {k: {'path': str(p[k]), 'sha256': hashlib.sha256(p[k].read_bytes()).hexdigest()}
               for k in ('setup', 'handeye_file', 'robot', 'mobile_config')}


def observation_digest(folder):
    parts = [hashlib.sha256((folder / name).read_bytes()).hexdigest()
             for name in ('snapshot.npz', 'target-mask.npz')]
    return hashlib.sha256(''.join(parts).encode()).hexdigest()


def prepare(folder):
    import numpy as np
    from PIL import Image, ImageDraw
    from capstone_curobo.calibration import import_in_base
    from capstone_curobo.segmentation import RgbDepthProjection
    from capstone_curobo.sam3_runtime import Sam3Session
    from capstone_curobo.frozen_target import load_target, snapshot_digest
    from capstone_curobo.calibration import load_handeye
    p, record = profile_record()
    request = json.loads((folder / 'request.json').read_text())
    source = folder / 'snapshot.npz'
    h = load_handeye(p['handeye_file'])
    frame = import_in_base(source, p['handeye_file'],
                           Path(h.get('fk_urdf_path', CORE.parent / 'rgbd_capture/models/piper_mdh.json')),
                           json.loads(p['setup'].read_text()))
    projection = RgbDepthProjection(frame)
    rgb = projection.rgb
    u, v = request['seed']
    x, y = int(u * rgb.shape[1]), int(v * rgb.shape[0])
    sam = Sam3Session(projection.exclusion.input_rgb(rgb), folder / 'sam3')
    try:
        mask, _ = sam.predict(x, y)
    finally:
        sam.close()
    np.savez_compressed(folder / 'target-mask.npz', rgb_mask=mask,
                        snapshot_sha256=snapshot_digest(source))
    load_target(folder / 'target-mask.npz', frame)  # require usable RGB-D, not just RGB
    yy, xx = np.nonzero(mask)
    box = (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1)
    image = Image.fromarray(rgb)
    boundary = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0)
                        & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
    annotated = rgb.copy(); annotated[boundary] = (255, 110, 0)
    scene = Image.fromarray(annotated)
    ImageDraw.Draw(scene).rectangle(box, outline=(255, 110, 0), width=4)
    scene.thumbnail((1280, 960)); scene.save(folder / 'scene.jpg', quality=90)
    pad = max(12, int(max(box[2] - box[0], box[3] - box[1]) * .2))
    crop = image.crop((max(0, box[0]-pad), max(0, box[1]-pad),
                       min(image.width, box[2]+pad), min(image.height, box[3]+pad)))
    crop.thumbnail((768, 768)); crop.save(folder / 'target.jpg', quality=95)
    with np.load(source, allow_pickle=False) as data:
        captured = json.loads(str(data['meta']))['host_monotonic_s']
    (folder / 'observation.json').write_text(json.dumps(dict(
        observation_id=observation_digest(folder),
        captured_monotonic=captured, profile=record, bbox=box), indent=2))


def collect(folder):
    from capstone_curobo.picking import pick_rgbd
    from capstone_curobo.app import prepare_runtime
    request = json.loads((folder / 'request.json').read_text())
    observation = json.loads((folder / 'observation.json').read_text())
    decision = json.loads((folder / 'decision.json').read_text())
    p, record = profile_record()
    if record != observation['profile']:
        raise ValueError('판단 후 로봇 모델·보정·장치 설정이 변경됐습니다.')
    if time.monotonic() - observation['captured_monotonic'] > 120:
        raise ValueError('판단 후 촬영 유효시간 초과')
    if observation_digest(folder) != observation['observation_id']:
        raise ValueError('판단 후 RGB-D 또는 대상 마스크가 변경됐습니다.')
    side = {'trash': 'left', 'lost_property': 'right'}[decision['category']]
    prepare_runtime()
    out = folder / 'pick'; out.mkdir()
    result = pick_rgbd(CORE, out, setup_path=p['setup'], handeye_path=p['handeye_file'],
                       robot=p['robot'], mobile_config=p['mobile_config'],
                       snapshot=folder / 'snapshot.npz', target_mask=folder / 'target-mask.npz',
                       drop_bin=side, stop_after='grasp', move=request['mode'] == 'execute',
                       max_age=120., fast=True, use_runtime=False)
    (folder / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    command, folder = sys.argv[1], Path(sys.argv[2]).resolve()
    if command not in ('prepare', 'collect'):
        raise ValueError('Unknown collection operation')
    try:
        from capstone_curobo.gpu_clock import GpuClockLimit
        with GpuClockLimit(.5, report_path=folder / f'{command}-gpu-clock.json'):
            (prepare if command == 'prepare' else collect)(folder)
    except BaseException as exc:
        (folder / f'{command}-error.json').write_text(json.dumps({'error': str(exc)}, ensure_ascii=False))
        raise


if __name__ == '__main__':
    main()
