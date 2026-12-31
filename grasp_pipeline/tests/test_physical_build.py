from contextlib import chdir
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from capstone_curobo.physical import build_physical, digest, model_context


class PhysicalBuildTests(unittest.TestCase):
    def test_relative_cli_paths_build_a_consistent_model_without_changing_acceptance(self):
        root = Path(__file__).resolve().parents[1]
        source = root/'calibration/physical_setup_cad_gap3mm_test.json'
        handeye = Path('calibration/handeye_cad_gap3mm.json')
        if not source.is_file() or not (root/'models/piper_nominal.yml').is_file():
            self.skipTest('Physical setup assets unavailable')
        with tempfile.TemporaryDirectory(prefix='physical-build-test-', dir=root/'runs') as folder:
            folder = Path(folder)
            setup = folder/'setup.json'
            shutil.copy2(source, setup)
            before = json.loads(setup.read_text())
            with chdir(root):
                config = build_physical(root, setup_path=setup.relative_to(root),
                                        handeye_path=handeye, out=(folder/'model').relative_to(root))
            self.assertTrue(config.is_absolute())
            context = model_context(config)
            self.assertEqual(context['sources'][str(setup)], digest(setup))
            after = json.loads(setup.read_text())
            self.assertEqual(after['planning_model'], str(config.relative_to(root)))
            for field in ('handeye_acceptance', 'execution_gates', 'execution_authorized'):
                self.assertEqual(after[field], before[field])
            self.assertFalse(context['execution_authorized'])


if __name__ == '__main__':
    unittest.main()
