"""Bench layout and every tunable number of the pipeline, in one place."""
import os
from dataclasses import dataclass
from pathlib import Path

PKG = Path(__file__).resolve().parent


def _first_existing(*paths):
    for p in paths:
        if p and Path(p).expanduser().exists():
            return Path(p).expanduser()
    return Path(paths[-1]).expanduser()


# Official ORCA v1 MuJoCo model (orcahand/orcahand_description @ b9b349a), used unmodified.
MODEL_XML = _first_existing(
    os.environ.get("ORCA_MODEL_XML"),
    *[p / ".upstream/orcahand_description/v1/scene_right.xml" for p in PKG.parents],
)
WRIST_HINGE = PKG / "data/wrist_hinge.json"
RUNS_ROOT = Path(os.environ.get("HAND_ALIGN_RUNS", "~/hand_align_runs")).expanduser()
# Joint travel saved by the servo console (panel_travel per servo).
HARDWARE_CAL = Path(os.environ.get("ORCA_HARDWARE_CAL",
                                   "~/.local/share/orcahand-servo-studio/calibration-hardware.json")).expanduser()


@dataclass(frozen=True)
class View:
    key: str        # short id used in every output file
    serial: str     # RealSense serial
    label: str      # human name


VIEWS = (View("c5", "216122070002", "cam5"), View("c6", "346222073068", "cam6"))
IMG_W, IMG_H = 1280, 720

# Servo id -> MuJoCo joint (right hand). Id 17 is the wrist; it is held, not mapped.
SID2J = {1: "right_index_pip", 2: "right_index_mcp", 3: "right_index_abd", 4: "right_middle_abd", 5: "right_pinky_abd",
         6: "right_pinky_pip", 7: "right_pinky_mcp", 8: "right_middle_pip", 9: "right_middle_mcp", 10: "right_ring_mcp",
         11: "right_ring_pip", 12: "right_ring_abd", 13: "right_thumb_mcp", 14: "right_thumb_abd", 15: "right_thumb_dip",
         16: "right_thumb_pip"}
JOINTS16 = [SID2J[s] for s in range(1, 17)]
SID2J_INV = {j: s for s, j in SID2J.items()}
WRIST_ID = 17
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CODE = {"palm": 1, "thumb": 2, "index": 3, "middle": 4, "ring": 5, "pinky": 6}
DISTAL = {"thumb": "right_thumb_dp", "index": "right_index_ip", "middle": "right_middle_ip", "ring": "right_ring_ip",
          "pinky": "right_pinky_ip"}
ABD_IDS = {3, 4, 5, 12, 14}

TAG_ID, TAG_SIDE_M = 320, 0.020      # AprilTag 36h11 on the wrist base

# --- segmentation (white printed hand on a dark table) ------------------------------------------------------------
PLAIN_V, PLAIN_S = 140, 70           # HSV value / saturation rule
STRICT_V, STRICT_S = 200, 40         # inside bright-background zones
MIN_BLOB_PX = 1500
HOLE_FILL_PX = 250
TAG_IGNORE_SCALE = 1.9               # ignore a quad 1.9x the tag around it (white tag border)
STATIC_IGNORE_MARGIN_PX = 13
BRIGHT_MARGIN_PX = 14                # bright zone: background pixels that pass the plain rule...
BRIGHT_MIN_FRACTION = 0.3            # ...in at least this fraction of the frames where the model says "no hand"
BRIGHT_MIN_UNCOVERED = 0.5           # ...and that are uncovered in at least half of the frames

# --- capture ---------------------------------------------------------------------------------------------------
SERIAL_PORT, BAUD = "/dev/ttyACM0", 1_000_000
LEVELS_UP = (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)
LEVELS_DOWN = (0.85, 0.65, 0.45, 0.25, 0.05)
LEVEL_HOLD_S = 0.6
RANDOM_POSES, RANDOM_SEED, RANDOM_HOLD_S = 24, 20261201, 1.4
TORQUE_HOLD, TORQUE_MOVE = 300, 400  # RAM torque limit (per mille) while holding / moving
CURRENT_PEAK_MA, CURRENT_MOVING_MA, CURRENT_OTHER_MA = 1200, 450, 350

# --- fit -------------------------------------------------------------------------------------------------------
FRAME_LEAD_S, FRAME_TAIL_S = 0.35, 0.02   # last frame in [hold start + lead, hold end - tail]
REACH_TOL, PUSH_TOL = 15, 8               # ticks: level not reached / another joint pushed
NEUTRAL_TOL = 15                          # ticks: a return-to-neutral hold counts as neutral
CONTACT_MM = 0.5                          # model fingers closer than this -> level excluded
HUBER = 3.0                               # px
WIDE_WINDOW_PX, WINDOW_PX = 45.0, 20.0
LOW_CONFIDENCE_DEG = 6.0                  # cam5-only vs cam6-only fits differ by more -> low confidence
WORKERS = int(os.environ.get("HAND_ALIGN_WORKERS", "14"))
