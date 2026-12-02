"""Printable files for each candidate cube: chamfered STL, 1:1 AprilTag sticker sheet (SVG + PDF), cube JSON.

Tag/face convention is the one of assets/objects_v4/cube.json (deploy pose solver format):
ID0 +x, ID1 -x, ID2 +y, ID3 -y, ID4 +z, ID5 -z; image right = u, image top = v.
Usage: python tools/cube_print_files.py --out site/cube/files
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cube_sizing import SIZES_MM, print_mass_g, tag_black_mm

FACES = [  # id, normal, u, v
    (0, (1, 0, 0), (0, 1, 0), (0, 0, 1)),
    (1, (-1, 0, 0), (0, -1, 0), (0, 0, 1)),
    (2, (0, 1, 0), (-1, 0, 0), (0, 0, 1)),
    (3, (0, -1, 0), (1, 0, 0), (0, 0, 1)),
    (4, (0, 0, 1), (1, 0, 0), (0, 1, 0)),
    (5, (0, 0, -1), (-1, 0, 0), (0, 1, 0)),
]
TOP_TOWARD = {0: 4, 1: 4, 2: 4, 3: 4, 4: 2, 5: 2}  # the tag's top edge points to this face
CHAMFER_MM = 1.0
EDGE_MARGIN_MM = 1.5  # sticker square = edge - 2*margin


def tag_bits():
    import cv2
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return {i: (cv2.aruco.generateImageMarker(dic, i, 8) > 127) for i in range(6)}


def stl(size_mm, path):
    import trimesh
    h, c = size_mm / 2, CHAMFER_MM
    pts = []
    for ax in range(3):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    p = np.array([sx * h, sy * h, sz * h], dtype=float)
                    p[ax] = np.sign(p[ax]) * (h - c)
                    pts.append(p)
    mesh = trimesh.convex.convex_hull(np.array(pts))
    mesh.export(path)
    return mesh


def cube_json(size_mm):
    s = size_mm / 1000
    h = s / 2
    black = tag_black_mm(size_mm) / 1000
    paper = (size_mm - 2 * EDGE_MARGIN_MM) / 1000
    verts = [[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)]
    tris = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
            [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    tags = []
    for i, n, u, v in FACES:
        n, u, v = map(np.array, (n, u, v))
        c = n * h
        b = black / 2
        corners = [c - u * b + v * b, c + u * b + v * b, c + u * b - v * b, c - u * b - v * b]
        tags.append(dict(id=i, center_m=c.round(6).tolist(), u=u.tolist(), v=v.tolist(),
                         black_size_m=black, paper_size_m=round(paper, 4),
                         corners_m=[p.round(6).tolist() for p in corners]))
    return dict(version='orca-rl-cube-v1', kind='cube', units='m', dictionary='DICT_APRILTAG_36h11',
                nominal_mass_kg=round(print_mass_g(size_mm, .15) / 1000, 4),
                dimensions_m=[s, s, s], vertices_m=verts, triangles=tris, tags=tags,
                chamfer_mm=CHAMFER_MM,
                notes='Mass is a 15% infill PLA estimate: weigh the finished tagged print and update. '
                      'Corners follow OpenCV order (top-left, top-right, bottom-right, bottom-left); '
                      'image top = v, image right = u. Sticker thickness not modelled.')


def sheet_layout(size_mm):
    paper = size_mm - 2 * EDGE_MARGIN_MM
    gap_x, gap_y = 22.0, 30.0
    x0 = (210 - (2 * paper + gap_x)) / 2
    y0 = 52.0
    cells = []
    for k in range(6):
        col, row = k % 2, k // 2
        cells.append((k, x0 + col * (paper + gap_x), y0 + row * (paper + gap_y)))
    return paper, cells


def label(i):
    return f'ID {i} - top edge toward ID {TOP_TOWARD[i]}'


def svg(size_mm, bits, path):
    black = tag_black_mm(size_mm)
    paper, cells = sheet_layout(size_mm)
    cell = black / 8
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
           '<rect width="210" height="297" fill="#fff"/>',
           f'<text x="18" y="18" font-family="Noto Sans CJK SC, PingFang SC, sans-serif" font-size="5.2" fill="#111">'
           f'ORCA Hand cube {size_mm} mm - AprilTag 36h11 - black square {black} mm</text>',
           '<text x="18" y="26" font-family="Noto Sans CJK SC, PingFang SC, sans-serif" font-size="3.6" fill="#333">'
           'Print at actual size (100 %) and check the 50 mm scale bar. Cut along the grey dashed lines.</text>',
           '<g stroke="#111" stroke-width=".3"><line x1="18" y1="34" x2="68" y2="34"/>'
           '<line x1="18" y1="31.5" x2="18" y2="36.5"/><line x1="68" y1="31.5" x2="68" y2="36.5"/></g>',
           '<text x="72" y="35.4" font-family="sans-serif" font-size="3.4" fill="#111">50 mm</text>']
    for i, x, y in cells:
        out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{paper:.2f}" height="{paper:.2f}" fill="none" '
                   f'stroke="#999" stroke-width=".25" stroke-dasharray="1.2 1"/>')
        bx, by = x + (paper - black) / 2, y + (paper - black) / 2
        for r in range(8):
            for c in range(8):
                if not bits[i][r, c]:
                    out.append(f'<rect x="{bx + c * cell:.3f}" y="{by + r * cell:.3f}" width="{cell + .02:.3f}" '
                               f'height="{cell + .02:.3f}" fill="#000"/>')
        out.append(f'<path d="M{x + paper / 2 - 2:.2f} {y - 1.6:.2f} l2 -2.4 l2 2.4 z" fill="#c33"/>')
        out.append(f'<text x="{x:.2f}" y="{y + paper + 5:.2f}" font-family="Noto Sans CJK SC, PingFang SC, sans-serif" '
                   f'font-size="3.6" fill="#111">{label(i)} (red arrow = top edge)</text>')
    out.append('</svg>')
    Path(path).write_text('\n'.join(out))


def pdf(size_mm, bits, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle, Polygon
    fam = None
    for f in font_manager.findSystemFonts():
        if 'NotoSansCJK-Regular' in f:
            font_manager.fontManager.addfont(f)
            fam = font_manager.FontProperties(fname=f).get_name()
            break
    if fam:
        plt.rcParams['font.family'] = fam
    black = tag_black_mm(size_mm)
    paper, cells = sheet_layout(size_mm)
    cell = black / 8
    fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 210); ax.set_ylim(297, 0); ax.axis('off')
    pt = 72 / 25.4  # points per mm
    ax.text(18, 18, f'ORCA Hand cube {size_mm} mm - AprilTag 36h11 - black square {black} mm', fontsize=5.2 * pt * .75)
    ax.text(18, 26, 'Print at actual size (100 %) and check the 50 mm scale bar. Cut along the grey dashed lines.',
            fontsize=3.6 * pt * .75, color='#333')
    ax.plot([18, 68], [34, 34], color='#111', lw=.3 * pt)
    ax.plot([18, 18], [31.5, 36.5], color='#111', lw=.3 * pt)
    ax.plot([68, 68], [31.5, 36.5], color='#111', lw=.3 * pt)
    ax.text(72, 35.4, '50 mm', fontsize=3.4 * pt * .75)
    for i, x, y in cells:
        ax.add_patch(Rectangle((x, y), paper, paper, fill=False, ec='#999', lw=.25 * pt, ls=(0, (3, 2.5))))
        bx, by = x + (paper - black) / 2, y + (paper - black) / 2
        for r in range(8):
            for c in range(8):
                if not bits[i][r, c]:
                    ax.add_patch(Rectangle((bx + c * cell, by + r * cell), cell + .02, cell + .02, fc='#000', ec='none'))
        ax.add_patch(Polygon([[x + paper / 2 - 2, y - 1.6], [x + paper / 2, y - 4], [x + paper / 2 + 2, y - 1.6]], fc='#c33'))
        ax.text(x, y + paper + 5, f'{label(i)} (red arrow = top edge)', fontsize=3.6 * pt * .75)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='site/cube/files')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    bits = tag_bits()
    for s in SIZES_MM:
        stl(s, out / f'cube_{s}mm.stl')
        (out / f'cube_{s}mm.json').write_text(json.dumps(cube_json(s), indent=1))
        svg(s, bits, out / f'tags_{s}mm.svg')
        pdf(s, bits, out / f'tags_{s}mm.pdf')
        print(s, 'ok')


if __name__ == '__main__':
    main()
