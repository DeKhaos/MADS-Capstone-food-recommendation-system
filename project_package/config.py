import os
import re
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

# Load environment variables from .env file if it exists
load_dotenv()

# Path env vars in .env may be written in any platform's form:
#   Windows:        E:\MADS-Capstone-food-recommendation-system
#   MSYS2/Git-Bash: /e/MADS-Capstone-food-recommendation-system
#   POSIX:          /home/user/MADS-Capstone-food-recommendation-system
_WIN_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/]")          # E:\x or E:/x
_MSYS_MOUNT_RE = re.compile(r"^/[A-Za-z](?:[\\/].*)?$")   # /e/x or /e


def _to_native_str(value) -> str:
    """Rewrite a path string written in any platform's form to the current OS's form."""
    s = str(value).strip()
    m = _WIN_DRIVE_RE.match(s)
    if m and os.name != "nt":
        # on POSIX an E:\x input means the MSYS2-style mount /e/x
        rest = s[2:].replace("\\", "/").lstrip("/")
        return f"/{m.group(1).lower()}/{rest}" if rest else f"/{m.group(1).lower()}"
    m = _MSYS_MOUNT_RE.match(s)
    if m and os.name == "nt":
        # on Windows an /e/x input means the drive path E:\x
        rest = s[2:].replace("/", "\\")
        return s[1].upper() + ":" + (rest or "\\")
    return s  # native form, relative path or UNC: pass through untouched


def to_native_path(value) -> Path:
    """Return a Path valid on the current OS, whatever path form the input uses."""
    return Path(_to_native_str(value))

# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]
# logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")
UI_DIR = PROJ_ROOT / "dash_app"

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJ_ROOT / "models"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# If tqdm is installed, configure loguru with tqdm.write
# https://github.com/Delgan/loguru/issues/135
try:
    from tqdm import tqdm

    logger.remove(0)
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
except ModuleNotFoundError:
    pass
