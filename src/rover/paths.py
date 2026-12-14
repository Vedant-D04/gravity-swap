"""Where bundled files live."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root
ASSETS = ROOT / "assets"
