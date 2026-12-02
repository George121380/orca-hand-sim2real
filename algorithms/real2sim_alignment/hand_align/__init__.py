"""Two-camera silhouette alignment for the ORCA Hand v1 (Feetech STS3215 build).

Estimates, from photos of the real hand, (1) a linear map from each servo's encoder ticks to the joint angle of the
unmodified official MuJoCo model and (2) the pose of each camera relative to the palm. See README.md in this folder.
"""
import os

# Rendering runs headless and in many worker processes: one thread each, software GL unless the caller chose one.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MUJOCO_GL", "osmesa")

__version__ = "1.0.0"
