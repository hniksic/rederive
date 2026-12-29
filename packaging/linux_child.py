"""Start a spawned Linux child on the bundled, optimized Python executable.

The bootloader has already extracted the extensions and set the library paths.
Use its own import hooks to read the same PYZ as the parent. Python's normal
site initialization is disabled and the bundle supplies the entire search path.
"""

import sys

sys._MEIPASS, sys._pyinstaller_pyz = sys.argv[1:3]
del sys.argv[1:3]
sys.path[:] = [
    sys._MEIPASS + "/base_library.zip",
    sys._MEIPASS + f"/python{sys.version_info.major}.{sys.version_info.minor}/lib-dynload",
    sys._MEIPASS,
]

import pyiboot01_bootstrap  # noqa: E402,F401
from multiprocessing.spawn import freeze_support  # noqa: E402

# The parent names its frozen entry point when preparing the child. Both
# processes have already executed it, so spawn must not try to read it as source.
__file__ = sys._MEIPASS + "/entry.py"
freeze_support()
