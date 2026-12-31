from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from capstone_curobo.run_resources import current_run, run_scoped


class RunResourcesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = self.root/'mobile.toml'

    def test_batch_and_nested_picks_share_one_camera_and_one_review_worker(self):
        observed = []
        @run_scoped
        def cycle(root, out, **options):
            observed.append(current_run())
        @run_scoped
        def batch(root, out, **options):
            for index in range(3):
                cycle(root, out/str(index), **options)
        with patch('capstone_curobo.capture.ResidentCapture') as camera, \
             patch('capstone_curobo.run_resources.ReviewQueue') as reviews:
            batch(self.root, self.root/'run', mobile_config=self.config)
        self.assertEqual(len(observed), 3)
        self.assertTrue(all(resource is observed[0] for resource in observed))
        camera.assert_called_once()
        camera.return_value.close.assert_called_once()
        reviews.assert_called_once()
        reviews.return_value.close.assert_called_once_with(cancel=False)
        self.assertIsNone(current_run())

    def test_ctrl_c_releases_resources_and_does_not_leak_scope_into_next_command(self):
        @run_scoped
        def interrupted(root, out, **options):
            raise KeyboardInterrupt()
        with patch('capstone_curobo.capture.ResidentCapture') as camera, \
             patch('capstone_curobo.run_resources.ReviewQueue') as reviews:
            with self.assertRaises(KeyboardInterrupt):
                interrupted(self.root, self.root/'run', mobile_config=self.config)
        camera.return_value.close.assert_called_once()
        reviews.return_value.close.assert_called_once_with(cancel=True)
        reviews.return_value.release.assert_not_called()
        self.assertIsNone(current_run())

    def test_cleanup_failure_does_not_hide_original_execution_error(self):
        @run_scoped
        def failed(root, out, **options):
            raise ValueError('motion failed')
        with patch('capstone_curobo.capture.ResidentCapture') as camera, \
             patch('capstone_curobo.run_resources.ReviewQueue') as reviews:
            camera.return_value.close.side_effect = RuntimeError('camera close failed')
            with self.assertRaisesRegex(ValueError, 'motion failed') as caught:
                failed(self.root, self.root/'run', mobile_config=self.config)
        reviews.return_value.close.assert_called_once_with(cancel=True)
        self.assertIn('camera close failed', caught.exception.__notes__[0])

    def test_interrupt_cancels_lookahead_before_releasing_camera_and_reviews(self):
        events=[]
        ahead=Mock()
        ahead.close.side_effect=lambda **options: events.append('lookahead')
        @run_scoped
        def interrupted(root,out,**options):
            current_run().lookahead=ahead
            raise KeyboardInterrupt()
        with patch('capstone_curobo.capture.ResidentCapture') as camera, \
             patch('capstone_curobo.run_resources.ReviewQueue') as reviews:
            camera.return_value.close.side_effect=lambda: events.append('camera')
            reviews.return_value.close.side_effect=lambda **options: events.append('reviews')
            with self.assertRaises(KeyboardInterrupt):
                interrupted(self.root,self.root/'run',mobile_config=self.config)
        ahead.close.assert_called_once_with(cancel=True)
        self.assertEqual(events,['lookahead','camera','reviews'])


if __name__ == '__main__':
    unittest.main()
