import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "skills" / "overview"), str(ROOT / "skills" / "l1-serving"),
                str(ROOT / "shared")]
