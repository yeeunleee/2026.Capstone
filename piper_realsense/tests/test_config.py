import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from capstone_mobile.config import load_config, project_root


class ConfigTests(unittest.TestCase):
    def test_local_log_directory_survives_working_directory_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config").mkdir()
            config = root / "config/mobile.toml"
            config.write_text('[camera]\nserial="example"\n[paths]\nlog_dir="logs"\n')
            result = load_config(config)
            self.assertEqual(result["paths"]["log_dir"], str(root / "logs"))

    def test_invalid_section_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "mobile.toml"
            config.write_text('camera="invalid"\n')
            with self.assertRaisesRegex(ValueError, "camera"):
                load_config(config)

    def test_explicit_activation_does_not_silently_use_another_project(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"CAPSTONE_MOBILE_ROOT": tmp}):
            with self.assertRaisesRegex(ValueError, "CAPSTONE_MOBILE_ROOT"):
                project_root()


if __name__ == "__main__":
    unittest.main()
