"""Run the release smoke test against the checkout.

The script drives the app by the words on the screen. A change to a prompt or
the way an answer is printed can break it even when the app works perfectly.
Only the release build can check what went into a bundle.
"""

import subprocess
import sys
import sysconfig
from pathlib import Path


def test_release_smoke_script(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "packaging" / "smoke.py"
    name = "rederive.exe" if sys.platform == "win32" else "rederive"
    binary = Path(sysconfig.get_path("scripts")) / name
    subprocess.run([sys.executable, script, binary], cwd=tmp_path, check=True)
