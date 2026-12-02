"""Synthetic check of cube_deploy.stickers: correct cube -> all OK; rotated sticker / swapped faces -> flagged with the right fix.
  cd ~/cube_deploy && .venv/bin/python tests/test_stickers.py
"""
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'tests'))
from cube_deploy.core import ASSETS, Planner  # noqa: E402
from cube_deploy.stickers import Tally, analyse_frame  # noqa: E402
from cube_deploy.tracker import detect_tags, load_cube, make_detector  # noqa: E402
from test_tracker_synthetic import Renderer, cam_pose, intrinsics, random_cube_pose  # noqa: E402

def variant(fn):
    d = json.loads((ASSETS / 'cube_55mm.json').read_text()); fn(d)
    p = Path(tempfile.mkdtemp()) / 'cube.json'; p.write_text(json.dumps(d)); return p

def rot_cw(d, tid):          # sticker tid rotated 90 deg clockwise as seen from outside: image right -> -v, image top -> u
    t = [x for x in d['tags'] if x['id'] == tid][0]
    u, v = np.array(t['u']), np.array(t['v'])
    t['u'], t['v'] = (-v).tolist(), u.tolist()

def swap(d, a, b):           # stickers a and b exchanged (each keeps "top edge" toward the same neighbour as before)
    ta = [x for x in d['tags'] if x['id'] == a][0]; tb = [x for x in d['tags'] if x['id'] == b][0]
    for k in ('center_m', 'u', 'v'):
        ta[k], tb[k] = tb[k], ta[k]

cases = {'correct': variant(lambda d: None), 'ID2 rotated 90 CW': variant(lambda d: rot_cw(d, 2)),
         'ID0/ID1 swapped': variant(lambda d: swap(d, 0, 1))}
K = intrinsics()['346222073068']; cube, det, A = load_cube(), make_detector(), Planner().A
for name, path in cases.items():
    rnd, rng, t = Renderer(path), np.random.default_rng(3), Tally()
    for _ in range(160):
        Tc = cam_pose(rng); Tw = random_cube_pose(rng, A, aligned_frac=.3)
        img, _ = rnd.render(np.linalg.inv(Tc) @ Tw, K, rng)
        t.add(analyse_frame(detect_tags(img, det), K, cube))
    ok, status, lines = t.verdict()
    print(f'== {name}: frames {t.frames}, all_ok={ok}'); print('\n'.join(lines))
