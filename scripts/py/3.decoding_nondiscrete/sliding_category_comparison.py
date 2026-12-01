"""Compatibility forwarding for old .1 commands to discrete group analysis."""
import importlib.util
from pathlib import Path
import sys


DISCRETE_FOLDER = Path(__file__).resolve().parent.parent / "3.decoding_discrete"
sys.path.insert(0, str(DISCRETE_FOLDER))
_spec = importlib.util.spec_from_file_location(
    "_discrete_sliding_group_compatibility",
    DISCRETE_FOLDER / "sliding_category_comparison.py",
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
main = _module.main
