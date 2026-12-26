"""Print .env values in the current OS's native path form (Makefile helper).

Usage: python scripts/native_env.py KEY [KEY ...]
Prints one converted value per line, in order; empty line when the key is unset.
"""

import os
import sys
from pathlib import Path

# Repo root importable regardless of install state (sys.path[0] is scripts/, and the
# Makefile may run with a python that lacks the editable install).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project_package.config import _to_native_str

for key in sys.argv[1:]:
    print(_to_native_str(os.environ.get(key, "")))
