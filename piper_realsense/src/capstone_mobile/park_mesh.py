"""Compatibility imports for the shared cuRobo CAD collision checker."""
from pathlib import Path
import sys

# The mobile CLI can be run independently of the cuRobo virtual environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'grasp_pipeline/src'))
from capstone_curobo.cad_clearance import (  # noqa: E402, F401
    CadClearanceRefiner, ROUNDING_MARGIN_M, separation_lower_bound,
)
