"""Compare recorded RGB-D processing only. Never opens the camera or robot."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from capstone_curobo.frames import DepthFrame
from capstone_curobo.gpu_clock import GpuClockLimit
from capstone_curobo.pipeline import preview_pipeline
from capstone_curobo.runtime_client import ROOT, Sam3ServiceSession, require_gpu_clock_limit, settings
from capstone_curobo.runtime_service import start_runtime, runtime_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Saved pick/cycle folder containing base-frame.npz and pipeline/plan.json')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--one-shot', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error('--repeats must be within [1, 10]')
    source = args.source.resolve()
    record = json.loads((source/'pick.json').read_text())
    transform = np.asarray(json.loads((source/'pipeline/plan.json').read_text())['T_graspbase_tool'])
    robot = Path(record['robot'])
    out = args.out or ROOT/'runs'/('resident-runtime-validation-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(source=str(source), motion_commands_sent=False, capture_included=False, runs=[])
    with GpuClockLimit(report_path=out/'gpu-clock.json', preserve_ceiling_hz=settings()['max_gpu_clock_hz']):
        summary['gpu_ceiling_hz'] = require_gpu_clock_limit()
        summary['startup'] = start_runtime(robot)
        modes = [('one-shot', False)] if args.one_shot else []
        modes += [(f'resident-{i+1}', True) for i in range(args.repeats)]
        for name, resident in modes:
            print('Processing', name, flush=True)
            folder = out/name
            folder.mkdir()
            started = time.perf_counter()
            report = preview_pipeline(DepthFrame.load(source/'base-frame.npz'), folder, ROOT/'assets',
                robot=robot, graspbase_to_tool=transform, fast=True, prompt='object',
                use_runtime=resident, stop_after='grasp')
            result = dict(name=name, elapsed_s=time.perf_counter()-started,
                          success=report.get('success'), timings_s=report['timings_s'],
                          planning_service=report.get('planning_service'))
            summary['runs'].append(result)
            print(json.dumps(result), flush=True)
            (out/'benchmark.json').write_text(json.dumps(summary, indent=2))
        # Verify the interactive head on a real object without opening a UI.
        from capstone_curobo.segmentation import RgbDepthProjection
        projection = RgbDepthProjection(DepthFrame.load(source/'base-frame.npz'))
        last = out/modes[-1][0]
        with np.load(last/'sam3-objects-001.npz', allow_pickle=False) as masks:
            yy, xx = np.nonzero(masks['masks'][0])
        folder = out/'click-check'
        session = Sam3ServiceSession(projection.exclusion.input_rgb(projection.rgb), folder)
        try:
            mask, details = session.predict(int(xx[len(xx)//2]), int(yy[len(yy)//2]))
            summary['click_check'] = dict(pixels=int(mask.sum()), runtime=details)
        finally:
            session.close()
        summary['workers_after'] = runtime_status()
        (out/'benchmark.json').write_text(json.dumps(summary, indent=2))
    print(out/'benchmark.json', flush=True)


if __name__ == '__main__':
    main()
