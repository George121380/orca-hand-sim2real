"""Frame constants the real-hand runtime needs, computed from the training scene (CPU MuJoCo, no physics).

  python scripts/deploy_constants.py --out exports/cube55-prim-final/deploy_constants.json
T_world_palm: pose of the MuJoCo right_palm body in the palm-up training world frame (wrist held at its ref).
Real2sim camera extrinsics are given relative to right_palm, so  p_world = T_world_palm @ T_palm_cam @ p_cam.
"""
import argparse
import json
import sys
from pathlib import Path
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orca_rl import params as P
from orca_rl.scene import PALM_CENTER, SceneConfig, build, rest_pose, MODEL

ap = argparse.ArgumentParser(); ap.add_argument("--params", default=str(P.DEFAULT_PACKAGE)); ap.add_argument("--out", required=True)
a = ap.parse_args()
m0 = mujoco.MjModel.from_xml_path(str(MODEL))
hp = P.load(a.params, {j: tuple(m0.joint("right_" + j).range) for j in P.JOINTS})
m, info = build(hp, SceneConfig(obj="cube"))
d = mujoco.MjData(m); mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
b = m.body("right_palm").id
T = np.eye(4); T[:3, :3] = d.xmat[b].reshape(3, 3); T[:3, 3] = d.xpos[b]
g_world = np.array(m.opt.gravity) / np.linalg.norm(m.opt.gravity)
wj = m.joint("right_wrist")
size = .055
out = dict(
    T_world_palm=T.round(9).tolist(),
    gravity_dir_in_palm=(T[:3, :3].T @ g_world).round(6).tolist(),
    palm_normal_tilt_deg=float(np.degrees(np.arccos(np.clip(-(T[:3, :3].T @ g_world) @ np.array([0, 0, 1.]), -1, 1)))),
    wrist_qpos_rad=float(d.qpos[wj.qposadr[0]]), wrist_ref_rad=float(m.jnt_qpos0[wj.id]) if hasattr(m, "jnt_qpos0") else None,
    palm_top_z=float(info.palm_top), palm_home_m=[float(PALM_CENTER[0]), float(PALM_CENTER[1]), float(info.palm_top + size / 2 + .002)],
    joints=list(hp.joints), lower=hp.lower.tolist(), upper=hp.upper.tolist(), rest_cupped=rest_pose("cupped").tolist(),
    real2sim_package=hp.source,
)
Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ("T_world_palm","gravity_dir_in_palm","palm_normal_tilt_deg","wrist_qpos_rad","wrist_ref_rad","palm_home_m")}, indent=1))
