"""Shared setup for the bench scripts: project root on sys.path and the
NVIDIA DLL directories registered before onnxruntime loads (as run.py does).

Import this module before anything that imports onnxruntime or modules.*.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
MEDIA = BENCH / "media"
RESULTS = BENCH / "results"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# modules/core.py sets this whenever --execution-provider is passed, which is
# how the app is always started (run-cuda.bat); keep the bench on par.
os.environ.setdefault("OMP_NUM_THREADS", "6")

if sys.platform == "win32":
    _sp = Path(sys.prefix) / "Lib" / "site-packages"
    _dirs = [_sp / "torch" / "lib", _sp / "tensorrt_libs"]
    _nvidia = _sp / "nvidia"
    if _nvidia.is_dir():
        _dirs += [p / "bin" for p in _nvidia.iterdir()]
    for _d in _dirs:
        if _d.is_dir():
            os.environ["PATH"] = str(_d) + os.pathsep + os.environ["PATH"]
            try:
                os.add_dll_directory(str(_d))
            except OSError:
                pass
