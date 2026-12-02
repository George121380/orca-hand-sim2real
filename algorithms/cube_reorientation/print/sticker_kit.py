"""Printable sticker kit for the 55 mm cube: page 1 = six AprilTag stickers at 100 %, page 2 = where/how to stick them.

  .venv/bin/python tools/sticker_kit.py --out site/cube/files/sticker_kit_55mm.pdf
Geometry follows site/cube/files/cube_55mm.json (black 40 mm, paper 52 mm, image top = v).
Tags are drawn as one compound path per sticker (no seams between cells). The orientation mark and the
ID label sit in the white margin in light colours so they do not disturb detection (checked by --check).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

BLACK, PAPER = 40.0, 52.0
NAMES = {0: 'right', 1: 'left', 2: 'back', 3: 'front (facing you)', 4: 'top', 5: 'bottom'}
ARROW_TO = {0: 'ID4 (top)', 1: 'ID4 (top)', 2: 'ID4 (top)', 3: 'ID4 (top)', 4: 'ID2 (back)', 5: 'ID2 (back)'}
PINK, GRAYTXT = '#f2a3a3', '#b8b8b8'


def bits(i):
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.generateImageMarker(dic, i, 8) > 127          # True = white, row 0 = top


def tag_path(b, x, y, size):
    """Compound path of all black cells of bit image b, drawn with top-left at (x, y), y down."""
    from matplotlib.path import Path as MPath
    n = b.shape[0]; c = size / n
    verts, codes = [], []
    for r in range(n):
        for k in range(n):
            if not b[r, k]:
                x0, y0 = x + k * c, y + r * c
                verts += [(x0, y0), (x0 + c, y0), (x0 + c, y0 + c), (x0, y0 + c), (x0, y0)]
                codes += [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY]
    return MPath(verts, codes)


def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in font_manager.findSystemFonts():
        if 'NotoSansCJK-Regular' in f:
            font_manager.fontManager.addfont(f)
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=f).get_name()
            break
    plt.rcParams['pdf.fonttype'] = 42
    return plt


PAGE = {'letter': (215.9, 279.4, 'US Letter'), 'a4': (210.0, 297.0, 'A4')}
SIZE = ['letter']


def page(plt):
    W, H, _ = PAGE[SIZE[0]]
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    return fig, ax


PT = 72 / 25.4 * .75      # font size for a glyph height of 1 mm (roughly)


def text(ax, x, y, s, size=3.4, **k):
    ax.text(x, y, s, fontsize=size * PT, va='top', **k)


def sticker(ax, i, x, y, label=True):
    from matplotlib.patches import PathPatch, Polygon, Rectangle
    ax.add_patch(Rectangle((x, y), PAPER, PAPER, fill=False, ec='#8c8c8c', lw=.25 * PT * 1.33, ls=(0, (4, 3))))
    m = (PAPER - BLACK) / 2
    ax.add_patch(PathPatch(tag_path(bits(i), x + m, y + m, BLACK), fc='#000', ec='none', lw=0))
    cx = x + PAPER / 2        # orientation mark: small light triangle at the paper's top edge, pointing up
    ax.add_patch(Polygon([[cx - 1.8, y + 3.0], [cx + 1.8, y + 3.0], [cx, y + 1.0]], fc=PINK, ec='none'))
    if label:
        ax.text(cx, y + PAPER - 1.2, f'ID {i}', fontsize=2.2 * PT, color=GRAYTXT, ha='center', va='bottom')


def page1(plt):
    fig, ax = page(plt)
    text(ax, 18, 14, 'ORCA Hand cube 55 mm - tag stickers (AprilTag 36h11, 40 mm black square)', 5.0)
    text(ax, 18, 23, f'Print on {PAGE[SIZE[0]][2]} at "actual size / 100 %", not "fit to page". Measure the scale bar below: 100 mm must measure 100 mm.', 3.1, color='#222')
    text(ax, 18, 29, 'Cut along the grey dashed lines (52 x 52 mm). The small light-red triangle marks the top edge. Layout on page 2.', 3.1, color='#222')
    y = 40
    ax.plot([18, 118], [y, y], color='#111', lw=.35 * PT * 1.33)
    for k in range(11):
        h = 3.0 if k % 5 == 0 else 1.8
        ax.plot([18 + 10 * k, 18 + 10 * k], [y - h, y], color='#111', lw=.3 * PT * 1.33)
    text(ax, 121, y - 2.8, '100 mm', 3.0)
    xs, ys = [18, 79, 140], [56, 140]
    for i in range(6):
        x, yy = xs[i % 3], ys[i // 3]
        sticker(ax, i, x, yy)
        text(ax, x, yy + PAPER + 3, f'ID {i} → {NAMES[i]}', 3.4)
        text(ax, x, yy + PAPER + 8.5, f'triangle toward {ARROW_TO[i]}', 3.0, color='#444')
    text(ax, 18, 222, 'Tips', 3.6)
    tips = ['Use plain matte paper; no clear tape on top (glare breaks detection).',
            'Glue the whole sticker flat with no lifted corners, centred, about 1.5 mm from every edge.',
            'Reprint any sticker you cut badly. Weigh the finished cube and use the mass in training (--cube-mass).',
            'Then run python -m cube_deploy.stickers and turn the cube in front of a camera: it checks every sticker.']
    for k, t in enumerate(tips):
        text(ax, 20, 229 + 6.5 * k, f'· {t}', 3.0, color='#222')
    return fig


def page2(plt):
    from matplotlib.patches import PathPatch, Polygon, Rectangle
    fig, ax = page(plt)
    text(ax, 18, 14, 'Page 2 - layout (face and orientation must both be right, or the tracked cube pose is wrong)', 5.0)
    f = 34.0; x0, y0 = 70, 30          # cube net: column ID2, ID4, ID3, ID5; ID1 left of ID4, ID0 right
    layout = {2: (1, 0, 2), 4: (1, 1, 0), 3: (1, 2, 0), 5: (1, 3, 2), 1: (0, 1, -1), 0: (2, 1, 1)}   # col, row, rot90 k
    for i, (c, r, k) in layout.items():
        x, y = x0 + c * f, y0 + r * f
        ax.add_patch(Rectangle((x, y), f, f, fc='#fafafa', ec='#555', lw=.3 * PT * 1.33))
        s = f * BLACK / PAPER; m = (f - s) / 2
        ax.add_patch(PathPatch(tag_path(np.rot90(bits(i), k), x + m, y + m, s), fc='#000', ec='none', lw=0))
        # mark at the sticker's top edge, rotated with the image
        cx, cy = x + f / 2, y + f / 2
        top = {0: (0, -1), 1: (-1, 0), 2: (0, 1), -1: (1, 0)}[k]    # direction of the image top in drawing coords
        tx, ty = cx + top[0] * (f / 2 - 1.6), cy + top[1] * (f / 2 - 1.6)
        px, py = -top[1], top[0]
        ax.add_patch(Polygon([[tx + px * 2.2 - top[0] * 1.4, ty + py * 2.2 - top[1] * 1.4],
                              [tx - px * 2.2 - top[0] * 1.4, ty - py * 2.2 - top[1] * 1.4],
                              [tx + top[0] * 1.0, ty + top[1] * 1.0]], fc='#d9534f', ec='none'))
        ax.text(x + 1.5, y + 1.2, f'ID{i}', fontsize=3.0 * PT, va='top', color='#0f6b5c', weight='bold')
        ax.text(x + f - 1.5, y + f - 1.2, NAMES[i].split('（')[0], fontsize=2.6 * PT, va='bottom', ha='right', color='#555')
    text(ax, 18, 34, 'Net', 3.6)
    text(ax, 18, 40, '(seen from outside,', 2.8, color='#444')
    text(ax, 18, 45, ' red triangle = top edge)', 2.8, color='#444')
    y = 172
    text(ax, 18, y, 'Stick them in this order:', 3.8)
    steps = ['Cube on the table in front of you. Top face first: ID4, triangle pointing away from you (back).',
             'Back ID2, front (facing you) ID3, right ID0, left ID1; on these four the triangle points up (toward ID4).',
             'Bottom last: roll the cube twice to the left (or right) so the bottom faces up, keeping ID2 at the back;',
             '    stick ID5 with its triangle toward the back (ID2). Rule: the ID4 and ID5 triangles both point to ID2.',
             'Check: with ID4 up and ID3 facing you, ID0 is right, ID1 left, ID2 back, ID5 bottom.',
             '        Seen from above, the sides run counter-clockwise ID0 -> ID2 -> ID1 -> ID3. Left/right swapped = wrong poses.']
    nums = ['1', '2', '3', '', '4', '']
    for k, (n, s) in enumerate(zip(nums, steps)):
        text(ax, 20, y + 8 + 7 * k, f'{n + "." if n else "  "} {s}', 3.0, color='#222')
    y2 = 228
    text(ax, 18, y2, 'Placing the cube in the hand:', 3.8)
    for k, s in enumerate(['Curl the hand into its rest pose (run.py rest). ID4 up, ID0 toward the fingertips, faces parallel to the fingers;',
                           'place it in the middle of the palm and let it settle (it leans about 12 deg toward the fingertips, as in simulation).',
                           'Run python -m cube_deploy.stickers first and check that every sticker reads "ok".']):
        text(ax, 20, y2 + 8 + 7 * k, s, 3.0, color='#222')
    return fig


def check(pdf_png_dir):
    """Render page 1 of the drawn stickers as an image and run the same detector the tracker uses."""
    plt = setup()
    fig = page1(plt)
    path = Path(pdf_png_dir) / 'sticker_check.png'
    fig.savefig(path, dpi=300); plt.close(fig)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
    out = {}
    for name, im in [('300dpi', img),
                     ('camera-like (5 mm cell = 11 px, blur)', cv2.GaussianBlur(cv2.resize(img, None, fx=11 / (5 / 25.4 * 300), fy=11 / (5 / 25.4 * 300),
                                                                                         interpolation=cv2.INTER_AREA), (0, 0), 1.0))]:
        corners, ids, _ = det.detectMarkers(im)
        got = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}
        # corner 0 must be the top-left (smallest x+y) for an upright sticker
        upright = {i: int(np.argmin(c.sum(1))) == 0 for i, c in got.items()}
        out[name] = dict(ids=sorted(got), upright=all(upright.values()) and len(got) == 6)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='site/cube/files/sticker_kit_55mm.pdf')
    ap.add_argument('--paper', choices=list(PAGE), default='letter')
    ap.add_argument('--raster', action='store_true', help='image-only PDF at 600 dpi (for printers whose PDF interpreter rejects fonts)')
    a = ap.parse_args()
    SIZE[0] = a.paper
    plt = setup()
    if a.raster:
        import io
        from PIL import Image
        pages = []
        for fn in (page1, page2):
            fig = fn(plt); buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=600); plt.close(fig)
            buf.seek(0); pages.append(Image.open(buf).convert('L'))
        out = Path(a.out)
        pages[0].save(out, 'PDF', save_all=True, append_images=pages[1:], resolution=600.0)
        print('wrote', out, [p.size for p in pages])
        return
    from matplotlib.backends.backend_pdf import PdfPages
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        for fn in (page1, page2):
            fig = fn(plt); pdf.savefig(fig); plt.close(fig)
            fig = fn(plt); fig.savefig(out.with_name(out.stem + f'_p{1 if fn is page1 else 2}.png'), dpi=110); plt.close(fig)
    print('wrote', out)
    print('detector check:', check(out.parent))


if __name__ == '__main__':
    main()
