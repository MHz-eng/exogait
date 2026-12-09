r"""Lets the scripts in this tools folder use the shared helper one folder up (scripts\_runner.py).
You never need to open or run this file."""
import importlib.util as _util
import sys as _sys
from pathlib import Path as _Path

_real = _Path(__file__).resolve().parents[1] / "_runner.py"
_spec = _util.spec_from_file_location("_exogait_runner", _real)
_mod = _util.module_from_spec(_spec)
_sys.modules["_exogait_runner"] = _mod
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("__")})
