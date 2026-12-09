import sys
from pathlib import Path

# Make `src/` importable (models.py, utils.py) when running `pytest` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
