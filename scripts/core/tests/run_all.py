"""Run every standalone test module and report failures."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    suites = sorted(HERE.glob("test_*.py"))
    failed = []
    for path in suites:
        proc = subprocess.run(
            [sys.executable, str(path)], capture_output=True, text=True)
        if proc.returncode == 0:
            print(f"PASS {path.name}")
        else:
            failed.append(path.name)
            print(f"FAIL {path.name}")
            print(proc.stdout)
            print(proc.stderr)
    if failed:
        print(f"FAILED: {failed}")
        return 1
    print(f"ALL TESTS PASS ({len(suites)} suites)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
