import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import Mock

import numpy as np

from capstone_curobo.frames import DepthFrame, synthetic_frame
from capstone_curobo.object_picker import ObjectPicker, Sam3ObjectPicker, rgb_labels
from capstone_curobo.perception import detect_objects


class ObjectPickerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.frame = synthetic_frame()
        self.frame.depth_m[20:35, 20:35] = .55
        self.write_rgb(self.frame, self.out/'snapshot.npz')
        self.objects, _ = detect_objects(self.frame)
        self.picker = ObjectPicker(self.frame, self.objects, self.frame.points()[0], self.out)
        self.addCleanup(self.picker.close)

    def write_rgb(self, frame, path, *, width=None, transform=None):
        h, w = frame.depth_m.shape
        k = frame.intrinsics
        meta = dict(color_intrinsics=dict(fx=float(k[0, 0]), fy=float(k[1, 1]),
                    ppx=float(k[0, 2]), ppy=float(k[1, 2]), coeffs=[0.]*5),
                    T_color_depth=(np.eye(4) if transform is None else transform).tolist())
        np.savez(path, rgb=np.zeros((h, width or w, 3), dtype=np.uint8), meta=json.dumps(meta))
        frame.meta['source_file'] = str(path)

    def test_rgb_click_selects_corresponding_depth_object(self):
        result = self.picker.choose('rgb', 80, 60)
        self.assertTrue(result['selectable'])
        self.assertEqual(result['object_index'], 1)
        self.assertTrue(self.objects[1]['mask'][60, 80])
        self.assertEqual(result['surface_points'], 720)

    def test_rgb_projection_uses_extrinsic_and_does_not_assume_same_pixels(self):
        transform = np.eye(4)
        transform[0, 3] = .10
        self.write_rgb(self.frame, self.out/'shifted.npz', transform=transform)
        _, labels = rgb_labels(self.frame, self.picker.labels['depth'])
        self.assertEqual(labels[60, 113], 1)
        self.assertEqual(labels[60, 80], -1)

    def test_nearer_nonobject_depth_occludes_an_object_in_rgb(self):
        frame = DepthFrame(np.array([[.5, 1.]], dtype=np.float32), np.eye(3), np.eye(4),
                           dict(world_frame='synthetic_base')).validate()
        transform = np.eye(4)
        transform[0, 3] = 1.
        self.write_rgb(frame, self.out/'occlusion.npz', width=4, transform=transform)
        _, labels = rgb_labels(frame, np.array([[-1, 0]], dtype=np.int32))
        self.assertEqual(labels[0, 2], -1)

    def test_clicking_background_clears_previous_selection(self):
        self.picker.choose('depth', 80, 60)
        self.assertFalse(self.picker.choose('depth', 5, 5)['selectable'])
        with self.assertRaisesRegex(ValueError, '먼저'):
            self.picker.confirm()

    def test_sam3_selects_its_mask_without_a_depth_cluster_proposal(self):
        rgb_mask = np.zeros(self.frame.depth_m.shape, bool)
        rgb_mask[45:75, 68:80] = True
        class Segmenter:
            closed = False
            def predict(self, x, y):
                self.point = (x, y)
                return rgb_mask, dict(score=.95)
            def close(self):
                self.closed = True
        segmenter = Segmenter()
        objects = []
        picker = Sam3ObjectPicker(self.frame, objects, np.empty((0, 3)), self.out,
                                 segmenter=segmenter)
        self.addCleanup(picker.close)
        result = picker.choose('rgb', 75, 60)
        self.assertTrue(result['selectable'])
        self.assertEqual(segmenter.point, (75, 60))
        np.testing.assert_array_equal(objects[0]['mask'], rgb_mask)
        self.assertFalse(objects[0]['object_cloud'].report['tsdf_used'])
        self.assertIs(objects[0]['points'], objects[0]['object_cloud'].points)
        self.assertEqual(result['surface_points'], len(objects[0]['points']))
        picker.confirm()
        record = json.loads((self.out/'target-selection.json').read_text())
        self.assertEqual(record['segmentation'], 'sam3')
        self.assertEqual(record['mask_pixels'], 360)
        self.assertTrue((self.out/'selected-mask.npz').is_file())

    def test_fixed_robot_pixels_cannot_be_clicked_even_with_a_high_score_segmenter(self):
        self.frame.meta['camera_serial'] = 'REPLACE_WITH_DEVICE_SERIAL'
        segmenter = Mock()
        objects = []
        picker = Sam3ObjectPicker(self.frame, objects, np.empty((0, 3)), self.out, segmenter=segmenter)
        self.addCleanup(picker.close)
        self.assertTrue(picker.projection.exclusion.mask[115, 10])
        result = picker.choose('rgb', 10, 115)
        self.assertFalse(result['selectable'])
        segmenter.predict.assert_not_called()
        self.assertEqual(objects, [])

    def test_server_requires_session_and_saves_only_confirmed_mask_identity(self):
        url = self.picker.start(open_browser=False)
        base = url.split('/?')[0]
        with self.assertRaises(HTTPError) as error:
            urlopen(base+'/state')
        self.assertEqual(error.exception.code, 403)
        with urlopen(url) as response:
            page = response.read().decode()
            self.assertIn('이 물체로 계획', page)

        def post(path, payload):
            req = Request(base+path, data=json.dumps(payload).encode(), headers={
                'Content-Type': 'application/json', 'X-Picker-Token': self.picker.token})
            with urlopen(req) as response:
                return json.loads(response.read())

        self.assertEqual(post('/click', dict(view='rgb', x=80, y=60))['object_index'], 1)
        self.assertEqual(post('/confirm', {})['object_index'], 1)
        self.assertEqual(self.picker.wait(timeout=1.), 1)
        record = json.loads((self.out/'target-selection.json').read_text())
        self.assertEqual(record['object_index'], 1)
        self.assertEqual(record['mask_pixels'], 720)
        self.assertEqual(record['source_file'], self.frame.meta['source_file'])
        with self.assertRaisesRegex(ValueError, '완료'):
            self.picker.choose('depth', 27, 27)


if __name__ == '__main__':
    unittest.main()
