"""
Run every backend test file in its own process and tally. From capstone_pipeline:

    app/backend/venv/bin/python -m app.backend.tests.run_all

Needs the live graph (capstone-neo4j). No test calls Gemini.
"""
import re
import subprocess
import sys

FILES = ["test_parser_checks", "test_frozen_stats", "test_guards", "test_jobs", "test_ask", "test_labels", "test_api"]


def main():
    total_p = total_f = 0
    for f in FILES:
        r = subprocess.run([sys.executable, "-m", f"app.backend.tests.{f}"], capture_output=True, text=True)
        m = re.search(r"(\d+) passed, (\d+) failed", r.stdout)
        p, fl = (int(m.group(1)), int(m.group(2))) if m else (0, 1)
        total_p, total_f = total_p + p, total_f + fl
        print(f"{f:22s} {p:3d} passed, {fl} failed" + ("" if m else "  (crashed)"))
        if fl or not m:
            print("\n".join(l for l in r.stdout.splitlines() if l.startswith("FAIL")) or r.stderr[-1500:])
    print(f"\nTOTAL {total_p} passed, {total_f} failed")
    sys.exit(1 if total_f else 0)


if __name__ == "__main__":
    main()
