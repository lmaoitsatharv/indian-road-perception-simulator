"""Run evaluate_carla_road.py, unchanged, where PyAV is not installed.

The evaluator scores saved PNG frames and never decodes video, but imports three helpers (distribution,
protected_files, weight_fingerprint) from predict_road_video.py, which imports av at the top for its video
functions. When av is missing, a stand-in takes its place; using it raises, so nothing can quietly depend on it.
"""
from pathlib import Path
import runpy
import sys
import types

ROOT = Path(__file__).resolve().parents[1]


class _NoPyAV(types.ModuleType):
    def __getattr__(self, name):
        raise ImportError(f"PyAV is not installed here (av.{name}); video decoding is unavailable")


try:
    import av  # noqa: F401
except ImportError:
    sys.modules["av"] = _NoPyAV("av")
sys.path.insert(0, str(ROOT))
sys.argv[0] = str(ROOT / "evaluate_carla_road.py")
runpy.run_path(str(ROOT / "evaluate_carla_road.py"), run_name="__main__")
