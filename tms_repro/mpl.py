from __future__ import annotations

import os
import tempfile
from pathlib import Path


def setup_matplotlib_cache() -> None:
    cache_root = Path(tempfile.gettempdir())
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib-cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg-cache"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
