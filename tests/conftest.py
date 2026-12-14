"""Make the project folder importable (hand_utils, train, app, ...)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "assets" / "signs"   # sign_XX.png = photo of sign XX (BdSL47 paper, Table 2)
sys.path.insert(0, str(ROOT))
