import os
from pathlib import Path

APP_NAME = "chatllm"
APP_PATH = Path(__file__).parent.absolute()

__version__ = "1.0.0"

version_file = APP_PATH / "VERSION"
if version_file.exists():
    try:
        with open(version_file,"r") as f:
            __version__ = f.read().strip().replace("\n", "")
    except Exception:
        pass