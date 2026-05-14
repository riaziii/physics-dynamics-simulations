"""Tiny standalone test runner.

The project depends only on NumPy and Matplotlib, so the test files are
written to run *without* pytest installed. They are still plain ``test_*``
functions, so ``pytest`` will also discover and run them if it is available.

Each test module ends with::

    if __name__ == "__main__":
        run_tests(globals())
"""
from __future__ import annotations

import os
import sys
import traceback

# Make the project root importable from any test module.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_tests(namespace: dict) -> int:
    """Run every ``test_*`` callable in ``namespace``; return the exit code."""
    tests = sorted(
        (name, obj)
        for name, obj in namespace.items()
        if name.startswith("test_") and callable(obj)
    )
    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {name}: {exc}")
            traceback.print_exc()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR {name}: {exc!r}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"PASS  {name}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0
