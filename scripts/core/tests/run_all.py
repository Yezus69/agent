"""Run every standalone test module and report failures."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main() -> int:
    suites = [
        (
            "test_contracts.py",
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                str(REPO / "tests" / "test_contracts.py"),
            ],
        ),
        *(
            (path.name, [sys.executable, str(path)])
            for path in sorted(HERE.glob("test_*.py"))
        ),
    ]
    failed = []
    for name, command in suites:
        proc = subprocess.run(
            command,
            capture_output=True,
            cwd=REPO,
            text=True,
        )
        if proc.returncode == 0:
            print(f"PASS {name}")
        else:
            failed.append(name)
            print(f"FAIL {name}")
            print(proc.stdout)
            print(proc.stderr)
    if failed:
        print(f"FAILED: {failed}")
        return 1
    print(f"ALL TESTS PASS ({len(suites)} suites)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
