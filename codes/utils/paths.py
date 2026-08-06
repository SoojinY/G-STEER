from __future__ import annotations

import os
from pathlib import Path


def package_root() -> Path:
    env_root = os.environ.get("GSTEER_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]
