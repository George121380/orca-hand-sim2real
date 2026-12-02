"""RealSense colour recorder, run as a child process by `hand_align capture`.

Streams every camera, prints READY <intrinsics json> once all of them deliver frames, saves JPEGs from 'start' until
'stop' (read from stdin), then writes frames/index.json:
    [serial, seq, wall_time_s, realsense_global_time_ms, timestamp_domain, file_name, null]
"""
import json
import os
import queue
import sys
import threading
import time

MODES = ((1280, 720, 30), (1280, 720, 15))     # USB2 cameras only manage 15 fps at 720p


def main(out_dir, serials):
    import cv2
    import numpy as np
    import pyrealsense2 as rs

    os.makedirs(out_dir, exist_ok=True)
    rec = {"on": False, "stop": False, "index": []}
    lock = threading.Lock()
    wq = queue.Queue()
    intr, alive = {}, {}

    def writer():
        while True:
            item = wq.get()
            if item is None:
                return
            with open(item[0], "wb") as f:
                f.write(item[1])

    def cam(serial):
        pipe = rs.pipeline()
        for w, h, fps in MODES:
            try:
                cfg = rs.config()
                cfg.enable_device(serial)
                cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
                prof = pipe.start(cfg)
                break
            except Exception:
                pipe = rs.pipeline()
        else:
            print(f"ERROR camera {serial} did not start", flush=True)
            return
        it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intr[serial] = {"width": it.width, "height": it.height, "fx": it.fx, "fy": it.fy, "ppx": it.ppx, "ppy": it.ppy,
                        "model": str(it.model), "coeffs": list(it.coeffs)}
        seq = 0
        try:
            while not rec["stop"]:
                fs = pipe.wait_for_frames(3000)
                c = fs.get_color_frame()
                if not c:
                    continue
                alive[serial] = True
                if rec["on"]:
                    ok, buf = cv2.imencode(".jpg", np.asanyarray(c.get_data()), [cv2.IMWRITE_JPEG_QUALITY, 80])
                    name = f"{serial}_{seq:07d}.jpg"
                    wq.put((os.path.join(out_dir, name), buf.tobytes()))
                    with lock:
                        rec["index"].append([serial, seq, time.time(), c.get_timestamp(), str(c.get_frame_timestamp_domain()), name, None])
                seq += 1
        finally:
            pipe.stop()

    wt = threading.Thread(target=writer, daemon=True)
    wt.start()
    threads = [threading.Thread(target=cam, args=(s,), daemon=True) for s in serials]
    for t in threads:
        t.start()
    t0 = time.time()
    while len(alive) < len(serials):
        if time.time() - t0 > 20:
            print(f"ERROR cameras not streaming: {sorted(set(serials) - set(alive))}", flush=True)
            rec["stop"] = True
            return 1
        time.sleep(0.1)
    print("READY " + json.dumps(intr), flush=True)
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "start":
            rec["on"] = True
            print("RECORDING", flush=True)
        elif cmd == "stop":
            break
    rec["on"], rec["stop"] = False, True
    for t in threads:
        t.join(timeout=5)
    wq.put(None)
    wt.join()
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(rec["index"], f)
    print(f"DONE {len(rec['index'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2].split(",")))
