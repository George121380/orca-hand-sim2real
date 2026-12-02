"""Side-by-side MP4 (cam5 | cam6, 10 fps, H.264 + faststart, Safari-safe) from a run recorded with --record.
  python tools/make_video.py runs/live-YYYYmmdd-HHMMSS"""
import subprocess
import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
run = Path(sys.argv[1]); fr = run / 'frames'
cams = ['216122070002', '346222073068']
files = {c: sorted(fr.glob(f'{c}_*.jpg'), key=lambda p: float(p.stem.split('_')[1])) for c in cams}
ts = {c: np.array([float(p.stem.split('_')[1]) for p in files[c]]) for c in cams}
t0, t1 = max(ts[c][0] for c in cams if len(ts[c])), min(ts[c][-1] for c in cams if len(ts[c]))
with tempfile.TemporaryDirectory() as td:
    k = 0
    for t in np.arange(t0, t1, .1):
        imgs = []
        for c in cams:
            i = int(np.argmin(np.abs(ts[c] - t))); imgs.append(cv2.imread(str(files[c][i])))
        h = min(im.shape[0] for im in imgs)
        row = np.hstack([cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)) for im in imgs])
        cv2.putText(row, f'{t - t0:5.1f} s', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
        cv2.imwrite(f'{td}/{k:05d}.jpg', row); k += 1
    out = run / 'video.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '10', '-i', f'{td}/%05d.jpg', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-movflags', '+faststart', str(out)], check=True)
print('wrote', out, k, 'frames')
