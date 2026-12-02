import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("tools/sts3215", "tools/bench", "algorithms/real2sim_alignment"):
    sys.path.insert(0, str(ROOT / sub))
