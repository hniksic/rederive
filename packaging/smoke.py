#!/usr/bin/env python3
"""Check a frozen executable's command line, resources and workers.

Run against each release binary, e.g. `uv run python packaging/smoke.py dist/rederive`.
On Linux add `--check-python` to compare the workers to the build interpreter.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("binary", type=Path, help="the executable the spec built")
    parser.add_argument(
        "--check-python", action="store_true", help="check the Linux workers against this Python"
    )
    args = parser.parse_args()
    binary = args.binary
    print(f"Checking {binary}", flush=True)

    refused = subprocess.run(
        [binary, "no-such-worksheet.mth"], capture_output=True, text=True, timeout=30
    )
    if refused.returncode != 2:
        raise SystemExit(f"expected exit 2, got {refused.returncode}: {refused.stderr}")

    # The release workflow also compares the versions to .python-version and uv.lock.
    version = subprocess.run(
        [binary, "--version"], capture_output=True, text=True, check=True, timeout=30
    )
    print(version.stdout, end="", flush=True)
    reported = dict(
        line.split(maxsplit=1)
        for line in version.stdout.splitlines()
        if len(line.split(maxsplit=1)) == 2
    )
    for name in ("rederive", "Python", "sympy", "mpmath", "Qt", "pyqtgraph"):
        if not reported.get(name, "")[:1].isdigit():
            raise SystemExit(f"missing version for {name}")

    command = [binary, "--self-test"]
    if args.check_python:
        command.append(sys.executable)
    subprocess.run(command, check=True, timeout=120)


if __name__ == "__main__":
    main()
