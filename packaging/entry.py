"""PyInstaller entry point, which calls `freeze_support` before `main`.

In a frozen program, spawning the worker re-runs the executable, so the child starts here
with multiprocessing's arguments. `freeze_support` recognizes those and runs the worker
instead of the app. It must run before `main`, which rejects unknown arguments. That is
why the program is frozen from this module rather than from `rederive/__main__.py`.
"""

import multiprocessing
import os
import sys


def linux_child():
    """Re-enter the spawn protocol with the same interpreter as the build."""
    import pyimod02_importers

    # PyInstaller's importer reads the embedded PYZ at this byte offset.
    archive = pyimod02_importers.pyz_archive
    pyz = f"{archive._filename}?{archive._start_offset}"
    root = sys._MEIPASS
    python = os.path.join(root, "python-worker")
    environment = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    environment.update(PYTHONHOME=root, PYTHONHASHSEED="0")
    os.execve(
        python,
        [python, "-BPS", os.path.join(root, "linux_child.py"), root, pyz, *sys.argv[1:]],
        environment,
    )


if __name__ == "__main__":
    if sys.platform == "linux" and sys.argv[1:2] == ["--multiprocessing-fork"]:
        linux_child()
    multiprocessing.freeze_support()

    if sys.argv[1:2] == ["--self-test"]:
        import asyncio

        import self_test

        asyncio.run(self_test.run(*sys.argv[2:]))
        sys.exit(0)

    from rederive.__main__ import main

    sys.exit(main())
