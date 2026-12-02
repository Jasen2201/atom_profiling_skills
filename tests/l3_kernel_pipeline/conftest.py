import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "skills" / "l3-kernel-pipeline"), str(ROOT / "shared")]
