"""ChangeWAM as an add-on to 4D-WAM."""
from pathlib import Path
import sys

_vendor = Path(__file__).resolve().parent / "vendor"
_existing = sys.modules.get("fastwam")
if _existing is not None and not Path(_existing.__file__).resolve().is_relative_to(_vendor):
    raise ImportError("An incompatible FastWAM is already imported. Start a clean Python process.")
sys.path.insert(0, str(_vendor))

from .model import build_model, load_checkpoint
from .policy import LiberoPolicy

__all__ = ["build_model", "load_checkpoint", "LiberoPolicy"]
