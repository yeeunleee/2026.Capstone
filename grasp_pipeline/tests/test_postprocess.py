import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from capstone_curobo.postprocess import ReviewQueue, render_job


ROOT = Path(__file__).resolve().parents[1]


class PostprocessTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.queue = ReviewQueue(ROOT, self.out)
        self.addCleanup(lambda: self.queue.close(cancel=True) if self.queue.process is not None
                        and self.queue.process.poll() is None else None)

    def enqueue_image(self, index, value):
        snapshot = self.out/f'cycle-{index}.npz'
        np.savez(snapshot, rgb=np.full((8, 8, 3), value, np.uint8))
        image = self.out/f'cycle-{index}.png'
        self.queue.submit('snapshot_rgb', snapshot=str(snapshot), output=str(image))
        return image

    def test_real_cpu_worker_waits_for_release_and_keeps_cycle_inputs_separate(self):
        first = self.enqueue_image(0, 23)
        self.assertIsNone(self.queue.process)
        self.assertFalse(first.exists())
        self.queue.release()
        process = self.queue.process
        second = self.enqueue_image(1, 181)
        deadline = time.monotonic()+10.
        while not first.exists():
            self.assertIsNone(process.poll())
            if time.monotonic() > deadline:
                self.fail('CPU-only review worker did not publish the first image')
            time.sleep(.03)
        self.assertFalse(second.exists())  # Next cycle is still planning.
        self.assertFalse((self.queue.spool/'000001.job.json').exists())
        self.queue.release()
        self.assertIs(self.queue.process, process)
        self.queue.close()
        np.testing.assert_array_equal(cv2.imread(str(first)), np.full((8, 8, 3), 23, np.uint8))
        np.testing.assert_array_equal(cv2.imread(str(second)), np.full((8, 8, 3), 181, np.uint8))
        summary = json.loads(self.queue.manifest.read_text())
        self.assertEqual(summary['completed'], 2)
        self.assertEqual(summary['failed'], 0)
        self.assertEqual(process.returncode, 0)

    def test_optional_review_failure_is_recorded_and_later_jobs_complete(self):
        self.queue.submit('unknown_operation')
        image = self.enqueue_image(1, 90)
        self.queue.close()
        self.assertTrue(image.is_file())
        summary = json.loads(self.queue.manifest.read_text())
        self.assertEqual(summary['failed'], 1)
        self.assertEqual(summary['completed'], 1)
        self.assertEqual(summary['status'], 'failed')

    def test_cancel_before_release_does_not_start_a_worker(self):
        image = self.enqueue_image(0, 0)
        self.queue.close(cancel=True)
        self.assertIsNone(self.queue.process)
        self.assertFalse(image.exists())
        self.assertEqual(json.loads(self.queue.manifest.read_text())['cancelled'], 1)

    def test_failed_render_does_not_replace_a_previous_complete_image(self):
        image = self.out/'image.png'
        image.write_bytes(b'previous complete image')
        with self.assertRaises(FileNotFoundError):
            render_job(dict(operation='snapshot_rgb', arguments=dict(
                snapshot=str(self.out/'missing.npz'), output=str(image))))
        self.assertEqual(image.read_bytes(), b'previous complete image')

    def test_ctrl_c_while_draining_terminates_worker_and_records_cancellation(self):
        self.enqueue_image(0, 0)
        process = Mock(returncode=-15)
        process.stdin.closed = False
        process.wait.side_effect = [KeyboardInterrupt(), 0]
        self.queue.process = process
        with self.assertRaises(KeyboardInterrupt):
            self.queue.close()
        process.terminate.assert_called_once()
        self.assertEqual(json.loads(self.queue.manifest.read_text())['status'], 'cancelled')
        self.queue.process = None


if __name__ == '__main__':
    unittest.main()
