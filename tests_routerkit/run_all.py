"""Runs every tests_routerkit/test_*.py without pytest (pytest is not installed on the server). Usage: python tests_routerkit/run_all.py"""
import glob
import importlib
import os
import sys
import tempfile
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
try:
    import pytest  # noqa
except ImportError:
    class _Raises:
        def __init__(self, exc):
            self.exc = exc

        def __enter__(self):
            return self

        def __exit__(self, t, v, tb):
            if t is None:
                raise AssertionError("did not raise")
            return issubclass(t, self.exc)
    sys.modules["pytest"] = types.SimpleNamespace(raises=_Raises)

bad = total = 0
for path in sorted(glob.glob(os.path.join(HERE, "test_*.py"))):
    mod = importlib.import_module(os.path.basename(path)[:-3])
    for name in sorted(dir(mod)):
        if name.startswith("test_"):
            total += 1
            try:
                getattr(mod, name)()
                print("PASS", mod.__name__, name)
            except Exception:
                bad += 1
                print("FAIL", mod.__name__, name)
                traceback.print_exc()
print(f"{total} tests, failures: {bad}")
sys.exit(1 if bad else 0)
