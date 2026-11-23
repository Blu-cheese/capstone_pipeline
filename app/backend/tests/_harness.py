"""
Minimal test harness in the repo's style (plain checks and a tally, no pytest).
Each test file runs standalone from capstone_pipeline:

    app/backend/venv/bin/python -m app.backend.tests.test_parser_checks
"""
import sys

_passed = 0
_failed = 0


def check(name, cond, extra=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"PASS  {name}")
    else:
        _failed += 1
        print(f"FAIL  {name}" + (f"  -- {extra}" if extra else ""))


def raises(name, fn, exc=Exception):
    """Check that fn raises exc. Returns the exception (or None)."""
    try:
        fn()
    except exc as e:
        check(name, True)
        return e
    except Exception as e:
        check(name, False, f"raised {type(e).__name__}: {e}")
        return None
    check(name, False, "did not raise")
    return None


def run(tests):
    for t in tests:
        print(f"\n--- {t.__name__}")
        try:
            t()
        except Exception as e:  # a crash in a test is a failure, not an abort
            import traceback
            traceback.print_exc()
            check(f"{t.__name__} ran without crashing", False, f"{type(e).__name__}: {e}")
    print(f"\n{_passed} passed, {_failed} failed")
    sys.exit(1 if _failed else 0)
