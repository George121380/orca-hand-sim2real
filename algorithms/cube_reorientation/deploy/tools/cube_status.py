"""Is the cube still on the hand?  Prints one JSON line: seen, distance from the palm centre (mm), height offset, tilt."""
import json
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from cube_deploy.tracker import CubeTracker  # noqa: E402
from cube_deploy.core import quat_to_mat  # noqa: E402
home = np.array(json.loads((HERE / 'assets/deploy_constants.json').read_text())['home_m'])
with CubeTracker(str(HERE / 'calib/latest.json')) as tr:
    t0 = time.monotonic(); L = None
    while time.monotonic() - t0 < 4:
        L = tr.latest() or L; time.sleep(.1)
if L is None:
    print(json.dumps(dict(seen=False, on_hand=False))); sys.exit(0)
R = quat_to_mat(L['quat']); off = 1000 * (L['pos'] - home)
tilt = float(np.degrees(np.arccos(np.clip(np.abs(R[2]).max(), -1, 1))))
on = bool(np.linalg.norm(off[:2]) < 45 and abs(off[2]) < 25)
print(json.dumps(dict(seen=True, on_hand=on, dist_mm=round(float(np.linalg.norm(off)), 1), dz_mm=round(float(off[2]), 1), tilt_deg=round(tilt, 1))))
