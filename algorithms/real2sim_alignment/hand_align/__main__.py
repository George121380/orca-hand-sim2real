"""hand_align command line.

    python -m hand_align capture [RUN]            drive the hand + record both cameras (~4 min)
    python -m hand_align fit RUN [--prior DIR]    initial guess, bright zones, bundle adjustment, export (~12 min)
    python -m hand_align report RUN               overlay sheets + fit video (~3 min)
    python -m hand_align preview RUN              segmentation check images (use before `fit` in a new scene)
"""
import argparse
import json
import pickle
import time
from pathlib import Path

from . import config as C

DEFAULT_PRIOR = C.PKG / "data/prior"


def cmd_capture(a):
    from .capture import capture
    run = Path(a.run) if a.run else C.RUNS_ROOT / time.strftime("%Y%m%d-%H%M")
    joints = [int(x) for x in a.joints.split(",")] if a.joints else None
    capture(run, joints=joints, random_poses=a.random)
    print("run:", run)


def cmd_fit(a):
    import cv2
    import numpy as np

    from .export import export
    from .init import load_prior, run_init
    from .model import Fit
    from .rundata import Run
    from .segment import bright_zone, segmenter_params
    from .solver import Log, run_ba

    run = Run(a.run)
    run.fit_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run.fit_dir / "fit.log")
    prior = load_prior(a.prior or DEFAULT_PRIOR)
    log("prior:", prior["source"])
    if a.skip_init:
        reg0 = json.load(open(run.fit_dir / "reg_init.json"))
        map0 = {j["joint"]: j for j in json.load(open(run.fit_dir / "map_init.json"))["joints"]}
    else:
        reg0, map0 = run_init(run, prior, log, search_neutral=a.search_neutral)
    F = Fit()
    for v in C.VIEWS:
        zone, n = bright_zone(run, F, v, np.array(reg0["T_cam_palm"][v.key]), map0)
        cv2.imwrite(str(run.fit_dir / f"bright_{v.key}.png"), (zone * 255).astype(np.uint8))
        log(f"{v.key}: bright-background zone {int(zone.sum())} px from {n} photos")
    del F
    segp = {v.key: segmenter_params(run, v) for v in C.VIEWS}
    D = run_ba(run, reg0, map0, segp, log, workers=a.workers, prior_map=None if a.no_prior_check else prior["mapping"])
    with open(run.fit_dir / "solver.pkl", "wb") as f:
        pickle.dump(D, f)
    export(run, D, prior)
    log("wrote", run.result_dir)
    print((run.result_dir / "report.txt").read_text())


def cmd_report(a):
    from .report import sheets, video
    from .rundata import Run
    run = Run(a.run)
    sheets(run)
    if not a.no_video:
        print("video:", video(run, a.procs))
    print("report:", run.report_dir)


def cmd_preview(a):
    """Segmentation of the first neutral photo per view: red = hand mask, green = bright zone, magenta = ignored."""
    import cv2

    from .rundata import Run
    from .segment import Segmenter, segmenter_params
    run = Run(a.run)
    out = run.fit_dir / "img"
    out.mkdir(parents=True, exist_ok=True)
    nh = run.neutral_hold()
    for v in C.VIEWS:
        seg = Segmenter(**segmenter_params(run, v))
        im = cv2.imread(run.frame_for(v.serial, nh))
        mk, ign = seg(im)
        o = im.copy()
        for m, col in ((mk, (0, 0, 255)), (seg.bright, (0, 255, 0)), (ign, (255, 0, 255))):
            cnts, _ = cv2.findContours(m.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(o, cnts, -1, col, 1)
        cv2.imwrite(str(out / f"seg_{v.key}.jpg"), o)
        print(out / f"seg_{v.key}.jpg")


def main():
    ap = argparse.ArgumentParser(prog="hand_align", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capture", help="drive the hand and record both cameras")
    p.add_argument("run", nargs="?", help=f"run folder (default {C.RUNS_ROOT}/<date-time>)")
    p.add_argument("--joints", help="comma-separated servo ids (default: all 16)")
    p.add_argument("--random", type=int, default=C.RANDOM_POSES, help="held-out random poses")
    p.set_defaults(fn=cmd_capture)
    p = sub.add_parser("fit", help="solve cameras + joint mapping")
    p.add_argument("run")
    p.add_argument("--prior", help="previous result folder (default: the bundled one)")
    p.add_argument("--workers", type=int, default=C.WORKERS)
    p.add_argument("--search-neutral", action="store_true", help="re-search neutral angles (after re-tightening tendons)")
    p.add_argument("--skip-init", action="store_true", help="reuse fit/reg_init.json and fit/map_init.json")
    p.add_argument("--no-prior-check", action="store_true", help="skip the 'prior mapping, cameras only' comparison")
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("report", help="overlay sheets and fit video")
    p.add_argument("run")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--procs", type=int, default=14)
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("preview", help="segmentation check images")
    p.add_argument("run")
    p.set_defaults(fn=cmd_preview)
    p = sub.add_parser("_video-chunk")
    p.add_argument("run")
    p.add_argument("i", type=int)
    p.add_argument("n", type=int)
    p.set_defaults(fn=lambda a: __import__("hand_align.report", fromlist=["x"]).video_chunk(
        __import__("hand_align.rundata", fromlist=["x"]).Run(a.run), a.i, a.n))
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
