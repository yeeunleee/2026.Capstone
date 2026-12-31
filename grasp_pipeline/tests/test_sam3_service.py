from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from capstone_curobo.sam3_service import Sam3Engine


class Sam3ServiceTests(unittest.TestCase):
    def test_image_leases_prevent_cross_request_masks_without_reloading_model(self):
        class Session:
            closed = False
            def __init__(self, image, out, **kwargs):
                self.out = Path(out)
                self.out.mkdir(parents=True)
                self.image = image
                self.info = dict(startup_s=10.)
                self.process = SimpleNamespace(pid=123, poll=lambda: None)
            def set_image(self, image):
                self.image = image
                return dict(encoding_s=.1)
            def predict(self, x, y):
                output = self.out/'mask.npz'
                mask = self.image[:, :, 0] > 0
                np.savez(output, mask=mask)
                return mask, dict(mask_file=str(output))
            def reset_image(self):
                self.image = None
            def close(self):
                self.closed = True

        with tempfile.TemporaryDirectory() as temporary, \
             patch('capstone_curobo.sam3_service.asset_signature', return_value=('same',)), \
             patch('capstone_curobo.sam3_service.worker_dir', return_value=Path(temporary)):
            root = Path(temporary)
            engine = Sam3Engine(Session)
            for i, value in enumerate([255, 0]):
                image = root/f'image-{i}.npy'
                np.save(image, np.full((4, 5, 3), value, np.uint8))
                token = str(i)
                stats = engine.handle(dict(action='begin', token=token, image=str(image)))
                self.assertEqual(stats['loads'], 1)
                if i == 1:
                    with self.assertRaisesRegex(ValueError, 'stale'):
                        engine.handle(dict(action='mask', token='0', x=0, y=0, output=str(root/'stale.npz')))
                with self.assertRaisesRegex(ValueError, 'session is active'):
                    engine.handle(dict(action='begin', token='other', image=str(image)))
                output = root/f'mask-{i}.npz'
                engine.handle(dict(action='mask', token=token, x=0, y=0, output=str(output)))
                with np.load(output) as data:
                    self.assertEqual(bool(data['mask'].any()), value != 0)
                if i == 0:
                    # An interrupted request may leave the image lease active.
                    engine.drain(cancel=True)
                    self.assertFalse(engine.session_active)
                else:
                    engine.handle(dict(action='release', token=token))
                self.assertFalse(engine.session.closed)
                self.assertIsNone(engine.session.image)
            session = engine.session
            engine.close()
            self.assertTrue(session.closed)
