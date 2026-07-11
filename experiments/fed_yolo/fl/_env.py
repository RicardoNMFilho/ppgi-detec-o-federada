"""Shared path/environment setup for the fl/ driver modules.

Importing this module puts the driver directory (for ``ultralytics_glue``) and
the experiments root (for ``fl_core``) on ``sys.path``, and exposes ``FED`` (the
fed_yolo root). Import it before importing ``fl_core`` or ``ultralytics_glue``.
"""
import os
import sys
from pathlib import Path

_FL_DIR = Path(__file__).resolve().parent          # .../fed_yolo/fl
_EXP_DIR = _FL_DIR.parents[1]                       # .../experiments
FED = Path(os.environ.get("FED", _FL_DIR.parent))   # .../fed_yolo

for _p in (str(_FL_DIR), str(_EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
