"""Runs all tests without pytest (pytest is not installed on the server). Usage: python tests_routerkit/run_plain2.py"""
import os
import sys
import traceback
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
import test_core
import test_harness

bad = 0
for mod in (test_core, test_harness):
    for name in sorted(dir(mod)):
        if name.startswith("test_"):
            try:
                getattr(mod, name)()
                print("PASS", name)
            except Exception:
                bad += 1
                print("FAIL", name)
                traceback.print_exc()
print("failures:", bad)
sys.exit(1 if bad else 0)
