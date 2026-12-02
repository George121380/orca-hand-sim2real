import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from hand_align import config as C  # noqa: E402
from hand_align.segment import Segmenter  # noqa: E402


def scene():
    im = np.full((C.IMG_H, C.IMG_W, 3), 30, np.uint8)           # dark table
    cv2.rectangle(im, (400, 200), (700, 500), (235, 235, 235), -1)  # white "hand"
    cv2.rectangle(im, (100, 100), (104, 104), (255, 255, 255), -1)  # speck (too small)
    cv2.rectangle(im, (900, 100), (1100, 300), (175, 175, 175), -1)  # light grey background patch
    return im


def test_white_blob_kept_specks_removed():
    mk, ign = Segmenter()(scene())
    assert mk[350, 550] and not mk[102, 102]
    assert mk[200:501, 400:701].mean() > 0.99
    assert not ign.any()


def test_bright_zone_uses_the_strict_rule():
    plain, _ = Segmenter()(scene())
    assert plain[200, 1000]                                       # grey patch passes the plain rule
    zone = np.zeros((C.IMG_H, C.IMG_W), bool)
    zone[80:320, 880:1120] = True
    strict, _ = Segmenter(bright=zone)(scene())
    assert not strict[200, 1000]                                  # ...but not the strict one
    assert strict[350, 550]


def test_tag_and_static_polygons_are_ignored():
    tag = [[540, 330], [560, 330], [560, 350], [540, 350]]
    poly = [[[900, 100], [1100, 100], [1100, 300], [900, 300]]]
    mk, ign = Segmenter(tag_corners=tag, static_polys=poly)(scene())
    assert ign[340, 550] and ign[200, 1000]
    assert not mk[200, 1000]                                      # static region masked out
