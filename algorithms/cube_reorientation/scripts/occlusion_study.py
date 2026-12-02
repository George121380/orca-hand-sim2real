"""How often would the cube tags be readable while the trained policy manipulates the cube?

Records the final policy in the planner task (held-out seeds, full randomisation), replays the frames in CPU
MuJoCo with segmentation rendering from candidate camera placements (real D435 intrinsics, 1280x720), and for
each tag layout counts a tag as readable when its whole black square is unoccluded (segmentation shows the cube
at every sample point), it faces the camera (< 75 deg) and each code cell spans >= T pixels.
Layouts: A = one 40 mm 36h11 tag per face (current); B = 2x2 tags of 20 mm (36h11, 2.5 mm cells);
C = 2x2 tags of 20 mm from 25h9 (7 cells, 2.86 mm cells).
  MUJOCO_GL=egl python scripts/occlusion_study.py --record --analyse
"""
import argparse
import itertools
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/occlusion'
W, H, FY = 1280, 720, 913.3
HOME = np.array([.1522, .0536, .1861])
LAYOUTS = {
    'A_1x40mm_36h11': dict(offsets=[(0, 0)], black=.040, cells=8),
    'B_2x2x20mm_36h11': dict(offsets=[(-.01325, .01325), (.01325, .01325), (-.01325, -.01325), (.01325, -.01325)], black=.020, cells=8),
    'C_2x2x20mm_25h9': dict(offsets=[(-.01325, .01325), (.01325, .01325), (-.01325, -.01325), (.01325, -.01325)], black=.020, cells=7),
}
FACES = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, -1, 0), (0, 0, 1)), ((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
         ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]   # normal, u, v
# camera placements: name -> (azimuth [deg]: 0 = camera on the wrist side (-x), 180 fingertip side, 90 thumb side (-y), -90 pinky side; elevation [deg]; distance [m])
CAMS = {f'{side}_{el}': (az, el, .38) for side, az in (('wrist', 0), ('tips', 180), ('thumb', 90), ('pinky', -90)) for el in (45, 65)}
CAMS['top_85'] = (0, 85, .38)


def record(a):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import eval_planner
    saved = []

    def grab(xml, frames, goals, dt, path, size):
        saved.append(dict(frames=np.array(frames), goals=np.array(goals)))
        (OUT / 'scene.xml').write_text(xml)
    eval_planner.render = grab
    sys.argv = ['eval_planner', '--checkpoint', a.checkpoint, '--worlds', '64', '--seconds', str(a.seconds), '--video',
                str(a.episodes), '--seed', '34000', '--out', str(OUT), '--tag', 'occl',
                '--set', json.dumps({'env.force_joint_spread': 1.0, 'env.force_range': [0.15, 0.6]})]
    eval_planner.main()
    np.savez_compressed(OUT / 'frames.npz', frames=np.stack([s['frames'] for s in saved]), goals=np.stack([s['goals'] for s in saved]))
    print('recorded', len(saved), 'episodes')


def cam_frame(az, el, dist):
    az, el = math.radians(az), math.radians(el)
    pos = HOME + dist * np.array([-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el)])
    fwd = HOME - pos; fwd /= np.linalg.norm(fwd)
    up = np.array([0, 0, 1.]) if el < math.radians(80) else np.array([1., 0, 0])
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    upc = np.cross(right, fwd)
    return pos, right, upc, fwd


def analyse(a):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco
    z = np.load(OUT / 'frames.npz')
    frames = z['frames'][:, ::a.stride]
    root = ET.fromstring((OUT / 'scene.xml').read_text())
    world = root.find('worldbody')
    fovy = math.degrees(2 * math.atan(H / 2 / FY))
    cams = {}
    for name, (az, el, dist) in CAMS.items():
        pos, right, upc, fwd = cam_frame(az, el, dist)
        cams[name] = (pos, right, upc, fwd)
        ET.SubElement(world, 'camera', name=name, pos=' '.join(map(str, pos)), xyaxes=' '.join(map(str, list(right) + list(upc))), fovy=str(fovy))
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W); r.enable_segmentation_rendering()
    ob = m.body('object').id
    cube_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == ob}
    half = .0275
    grid = np.linspace(-.5, .5, 9)
    # local sample points / corners for every tag: (layout, face, k) -> (pts (81,3), corners (4,3), normal)
    tags = {}
    for lname, L in LAYOUTS.items():
        for f, (n, u, v) in enumerate(FACES):
            n, u, v = map(np.array, (n, u, v))
            for k, (ou, ov) in enumerate(L['offsets']):
                c = n * half + u * ou + v * ov
                pts = np.array([c + u * L['black'] * x + v * L['black'] * y for x in grid for y in grid])
                cor = np.array([c + u * L['black'] * x + v * L['black'] * y for x, y in ((-.5, .5), (.5, .5), (.5, -.5), (-.5, -.5))])
                tags[(lname, f, k)] = (pts, cor, n)
    E, T = frames.shape[0], frames.shape[1]
    readable = {(l, c, th): np.zeros((E, T), int) for l in LAYOUTS for c in CAMS for th in (3, 4, 5)}
    sanity = []
    for e in range(E):
        for t in range(T):
            d.qpos[:] = frames[e, t]; mujoco.mj_forward(m, d)
            Rw, pw = d.xmat[ob].reshape(3, 3), d.xpos[ob]
            for cname, (cp, right, upc, fwd) in cams.items():
                r.update_scene(d, camera=cname)
                seg = r.render()[..., 0]
                Rc = np.stack([right, upc, fwd])        # world -> camera (x right, y up, z forward)

                def proj(P):
                    pc = (P - cp) @ Rc.T
                    return np.stack([W / 2 + FY * pc[:, 0] / pc[:, 2], H / 2 - FY * pc[:, 1] / pc[:, 2]], 1), pc[:, 2]
                ctr, _ = proj(pw[None])
                cx, cy = int(round(ctr[0, 0])), int(round(ctr[0, 1]))
                if 0 <= cx < W and 0 <= cy < H:
                    sanity.append(seg[cy, cx] in cube_geoms)
                for (lname, f, k), (pts, cor, n) in tags.items():
                    nw = Rw @ n
                    P = pw + pts @ Rw.T
                    ray = P.mean(0) - cp; ray /= np.linalg.norm(ray)
                    cosang = -nw @ ray
                    if cosang < math.cos(math.radians(75)):
                        continue
                    uv, depth = proj(P)
                    if (depth <= 0).any():
                        continue
                    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
                    if ui.min() < 0 or vi.min() < 0 or ui.max() >= W or vi.max() >= H:
                        continue
                    if not all(seg[y, x] in cube_geoms for x, y in zip(ui, vi)):
                        continue
                    cuv, _ = proj(pw + cor @ Rw.T)
                    side = min(np.linalg.norm(cuv[i] - cuv[(i + 1) % 4]) for i in range(4))
                    cell = side / LAYOUTS[lname]['cells']
                    for th in (3, 4, 5):
                        if cell >= th:
                            readable[(lname, cname, th)][e, t] += 1
        print(f'episode {e + 1}/{E} done', flush=True)
    dt = .05 * a.stride
    res = {}
    for th in (3, 4, 5):
        for lname in LAYOUTS:
            for combo in list(itertools.combinations(CAMS, 1)) + list(itertools.combinations(CAMS, 2)):
                n = sum(readable[(lname, c, th)] for c in combo)
                seen = n > 0
                gaps = []
                for e in range(E):
                    run = 0
                    for s in seen[e]:
                        run = 0 if s else run + 1
                        gaps.append(run)
                gaps = np.array(gaps) * dt
                res[f'{lname}|{"+".join(combo)}|T{th}'] = dict(seen=float(seen.mean()), two_plus=float((n >= 2).mean()),
                                                              mean_tags=float(n.mean()), longest_gap_s=float(gaps.max()),
                                                              frac_in_gap_over_0p5s=float((gaps > .5).mean()))
    (OUT / 'occlusion_results.json').write_text(json.dumps(res, indent=1))
    print('sanity (cube centre pixel rendered):', np.mean(sanity) if sanity else None)
    for th in (4, 3, 5):
        print(f'\n=== cell threshold {th} px ===')
        for lname in LAYOUTS:
            rows = sorted(((k, v) for k, v in res.items() if k.startswith(lname + '|') and k.endswith(f'T{th}')), key=lambda kv: -kv[1]['seen'])
            singles = [kv for kv in rows if '+' not in kv[0].split('|')[1]][:3]
            pairs = [kv for kv in rows if '+' in kv[0].split('|')[1]][:3]
            for k, v in singles + pairs:
                print(f'{k:55s} seen {v["seen"]:.3f}  2+ {v["two_plus"]:.3f}  mean {v["mean_tags"]:.2f}  longest gap {v["longest_gap_s"]:.2f}s  in>0.5s gaps {v["frac_in_gap_over_0p5s"]:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='runs/cube-p6/final-0640.pt')
    ap.add_argument('--episodes', type=int, default=8)
    ap.add_argument('--seconds', type=float, default=30)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--record', action='store_true')
    ap.add_argument('--analyse', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.record:
        import torch  # noqa: F401
        record(a)
    if a.analyse:
        analyse(a)


if __name__ == '__main__':
    main()
