"""SAM3-only subprocess; never imports the robot or planning runtime."""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import sys
import time

import numpy as np


def send(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def text_arrays(masks, scores, boxes, confidence, shape, *, keep=None):
    """Keep diagnostic proposals separate from the actual selection threshold."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    masks = np.asarray(masks, dtype=bool).reshape(len(scores), *shape)
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    # The worker supplies the original torch comparison so bf16 scalar
    # rounding at the threshold cannot change which masks reach planning.
    keep = scores > confidence if keep is None else np.asarray(keep, bool).reshape(-1)
    if keep.shape != scores.shape:
        raise ValueError('Selection mask must match SAM3 scores')
    return dict(masks=masks[keep], scores=scores[keep], boxes=boxes[keep],
                diagnostic_masks=masks, diagnostic_scores=scores, diagnostic_boxes=boxes,
                selected_indices=np.flatnonzero(keep))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        if not torch.cuda.is_available():
            raise RuntimeError('SAM3 requires the configured CUDA runtime')
        rgb = np.load(args.image, allow_pickle=False)
        model = build_sam3_image_model(checkpoint_path=str(args.checkpoint),
            load_from_HF=False, enable_inst_interactivity=True, device='cuda', eval_mode=True)
        processor = Sam3Processor(model)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            state = processor.set_image(Image.fromarray(rgb))
    send(dict(event='ready', startup_s=time.perf_counter()-started,
              torch=torch.__version__, device=torch.cuda.get_device_name(0)))
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get('close'):
                break
            if request.get('reset'):
                state = None
                rgb = None
                torch.cuda.synchronize()
                send(dict(event='reset'))
                continue
            if 'image' in request:
                rgb = np.load(request['image'], allow_pickle=False)
                if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                    raise ValueError('Image must be HxWx3 uint8 RGB')
                started = time.perf_counter()
                with contextlib.redirect_stdout(sys.stderr), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    # Release the previous embedding before encoding a live frame.
                    state = None
                    state = processor.set_image(Image.fromarray(rgb))
                send(dict(event='image', encoding_s=time.perf_counter()-started))
                continue
            if state is None:
                raise ValueError('Set a new image before requesting masks')
            if 'prompt' in request:
                prompt = request['prompt']
                confidence = request.get('confidence', .2)
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError('Text prompt must not be empty')
                if not isinstance(confidence, (float, int)) or not 0 < confidence < 1:
                    raise ValueError('Object confidence must be within (0, 1)')
                diagnostic_confidence = request.get('diagnostic_confidence', confidence)
                if (not isinstance(diagnostic_confidence, (float, int))
                        or not 0 < diagnostic_confidence <= confidence):
                    raise ValueError('Diagnostic confidence must be positive and no higher than selection confidence')
                started = time.perf_counter()
                with contextlib.redirect_stdout(sys.stderr), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    processor.reset_all_prompts(state)
                    processor.set_confidence_threshold(diagnostic_confidence)
                    output = processor.set_text_prompt(prompt=prompt.strip(), state=state)
                    keep = (output['scores'] > confidence).detach().cpu().numpy().reshape(-1)
                    masks = output['masks'].detach().cpu().numpy().astype(bool)
                    scores = output['scores'].detach().float().cpu().numpy().reshape(-1)
                    boxes = output['boxes'].detach().float().cpu().numpy().reshape(-1, 4)
                arrays = text_arrays(masks, scores, boxes, confidence, rgb.shape[:2], keep=keep)
                np.savez_compressed(request['output'], **arrays)
                send(dict(event='objects', prompt=prompt.strip(), count=len(arrays['scores']),
                          diagnostic_count=len(scores), diagnostic_confidence=float(diagnostic_confidence),
                          confidence=float(confidence), inference_s=time.perf_counter()-started))
                continue
            x, y = request['point']
            h, w = rgb.shape[:2]
            if type(x) is not int or type(y) is not int or not (0 <= x < w and 0 <= y < h):
                raise ValueError('Point must be inside the original RGB image')
            started = time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                masks, scores, _ = model.predict_inst(state,
                    point_coords=np.array([[x, y]], dtype=np.float32),
                    point_labels=np.array([1], dtype=np.int32), multimask_output=True)
            masks = np.asarray(masks, dtype=bool)
            scores = np.asarray(scores, dtype=float).reshape(-1)
            eligible = np.flatnonzero(masks[:, y, x] & np.isfinite(scores))
            if not len(eligible):
                raise ValueError('SAM3 did not return a mask containing the selected point')
            index = int(eligible[np.argmax(scores[eligible])])
            np.savez_compressed(request['output'], mask=masks[index], score=scores[index],
                                point=np.array([x, y]), scores=scores)
            send(dict(event='mask', score=float(scores[index]),
                      inference_s=time.perf_counter()-started))
        except Exception as exc:
            send(dict(error=f'{type(exc).__name__}: {exc}'))


if __name__ == '__main__':
    main()
