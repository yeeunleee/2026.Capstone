import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from capstone_curobo.diagnostics import atomic_json
from capstone_curobo.prompt_review import publish_prompt_review
from capstone_curobo.prompt_viewer import PAGE, PromptReviewServer, read_state


class PromptViewerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def publish(self, folder, *, empty=False):
        out = folder/'pipeline'
        out.mkdir(parents=True, exist_ok=True)
        rgb = np.full((40, 60, 3), 40 if empty else 90, np.uint8)
        masks = np.ones((0 if empty else 1, 40, 60), bool)
        scores = np.array([] if empty else [.7])
        objects = [] if empty else [dict(source_index=0, distance_m=.4)]
        details = dict(prompt='object', confidence=.3, rejected=[], raw_count=len(scores))
        publish_prompt_review(out, rgb, masks, scores, objects, details)
        atomic_json(out/'prompt-detection.json', details)

    def start_server(self):
        server = PromptReviewServer(self.root)
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
        thread.start()
        def close():
            server.shutdown()
            server.server_close()
            thread.join()
        self.addCleanup(close)
        return server, f'http://127.0.0.1:{server.server_port}'

    def test_rgb_raw_and_filtered_images_are_served_without_hardware(self):
        self.publish(self.root)
        server, base = self.start_server()
        with urlopen(f'{base}/state?token={server.token}') as response:
            state = json.load(response)
        self.assertEqual(state['raw_count'], 1)
        self.assertTrue(state['images']['raw'])
        self.assertEqual(state['rows'][0]['status'], 'accepted')
        images = {}
        for name in ('original', 'raw', 'accepted', 'overlay'):
            with urlopen(f'{base}/image/{name}?token={server.token}') as response:
                self.assertEqual(response.headers['Content-Type'], 'image/png')
                images[name] = response.read()
                self.assertTrue(images[name].startswith(b'\x89PNG'))
        self.assertNotEqual(images['overlay'], images['original'])

    def test_empty_detection_is_visible_after_batch_stops(self):
        self.publish(self.root, empty=True)
        atomic_json(self.root/'batch.json', dict(status='incomplete', prompt='object',
                    message='대상을 찾지 못했습니다.'))
        state = read_state(self.root)
        self.assertTrue(state['ready'])
        self.assertEqual(state['raw_count'], 0)
        self.assertEqual(state['stage'], 'incomplete')
        self.assertTrue(state['images']['original'])
        self.assertTrue(state['images']['raw'])
        self.assertIn('대상을 찾지', state['error'])

    def test_batch_switches_cycles_and_image_requests_keep_the_requested_frame(self):
        first, second = self.root/'cycles/000', self.root/'cycles/001'
        self.publish(first)
        self.publish(second, empty=True)
        atomic_json(self.root/'batch.json', dict(status='running', active_cycle='cycles/000'))
        before = read_state(self.root)
        atomic_json(self.root/'batch.json', dict(status='running', active_cycle='cycles/001'))
        after = read_state(self.root)
        self.assertEqual(before['raw_count'], 1)
        self.assertEqual(after['raw_count'], 0)
        self.assertNotEqual(before['revision'], after['revision'])
        server, base = self.start_server()
        with urlopen(f'{base}/image/raw?token={server.token}&cycle=cycles/000') as response:
            first_image = response.read()
        with urlopen(f'{base}/image/raw?token={server.token}&cycle=cycles/001') as response:
            self.assertNotEqual(first_image, response.read())

    def test_read_only_auth_and_cycle_boundaries(self):
        self.publish(self.root)
        server, base = self.start_server()
        with self.assertRaises(HTTPError) as error:
            urlopen(base+'/state')
        self.assertEqual(error.exception.code, 403)
        with self.assertRaises(HTTPError) as error:
            urlopen(f'{base}/image/raw?token={server.token}&cycle=../../')
        self.assertEqual(error.exception.code, 400)
        request = Request(f'{base}/confirm?token={server.token}', data=b'{}', method='POST')
        with self.assertRaises(HTTPError) as error:
            urlopen(request)
        self.assertEqual(error.exception.code, 405)

    def test_legacy_zero_detection_record_still_shows_status(self):
        out = self.root/'pipeline'
        out.mkdir()
        atomic_json(out/'prompt-detection.json', dict(prompt='object', confidence=.3, raw_count=0))
        state = read_state(self.root)
        self.assertTrue(state['ready'])
        self.assertEqual(state['raw_count'], 0)
        self.assertFalse(state['diagnostic_available'])

    def test_rendered_page_javascript_parses(self):
        node = shutil.which('node')
        if node is None:
            self.skipTest('Node is not installed')
        script = PAGE.split('<script>')[1].split('</script>')[0].replace('__TOKEN__', json.dumps('test-token'))
        result = subprocess.run([node, '--check', '-'], input=script, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
