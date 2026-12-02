"""Convex decomposition of the palm collision meshes (MuJoCo collides with each mesh's convex hull, which fills the
palm's cup by up to ~1 cm). Writes assets/palm_decomp/<mesh>_partNN.stl in the same units/frame as the source.
  python scripts/palm_decomp.py [--threshold 0.03]
Optional: only used with SceneConfig(palm_decomp=True); the released policy was trained without it."""
import argparse
import json
import sys
from pathlib import Path
import coacd
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from orca_rl.params import MODEL  # noqa: E402

SRC = MODEL.parent / 'assets/mjcf/right'
OUT = ROOT / 'assets/palm_decomp'
ap = argparse.ArgumentParser()
ap.add_argument('--threshold', type=float, default=0.03)
ap.add_argument('--meshes', nargs='*', default=['right_collision_palm', 'right_collision_palm_skin'])
a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
info = {}
for name in a.meshes:
    m = trimesh.load(SRC / f'{name}.stl', force='mesh')
    parts = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=a.threshold, preprocess_mode='auto', max_convex_hull=24)
    files = []
    for i, (v, f) in enumerate(parts):
        p = OUT / f'{name}_part{i:02d}.stl'
        trimesh.Trimesh(v, f).export(p); files.append(p.name)
    hull_vol = m.convex_hull.volume
    info[name] = dict(parts=files, mesh_volume=float(m.volume), hull_volume=float(hull_vol),
                      parts_volume=float(sum(trimesh.Trimesh(v, f).convex_hull.volume for v, f in parts)),
                      bounds=m.bounds.tolist())
    print(name, len(parts), 'parts; volume mesh %.3g, hull %.3g, parts %.3g' % (m.volume, hull_vol, info[name]['parts_volume']))
(OUT / 'info.json').write_text(json.dumps(info, indent=1))
