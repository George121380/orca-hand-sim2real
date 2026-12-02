#!/bin/bash
# One-factor stress tests on the nominal simulation (randomize 0), planner task, 60 s, 1024 worlds.
# usage: scripts/stress_eval.sh runs/X/ckpt.pt OUTDIR
cd "$(dirname "$0")/.."
CK=$1; OUT=$2; mkdir -p $OUT
P=params/hand_20261130
run() { python scripts/eval_planner.py --checkpoint $CK --params $P --worlds 1024 --seconds 60 --randomize 0 --tag "$1" --out $OUT --set "$2" > /dev/null 2>&1; }
run stress_nominal '{}'
run stress_force015 '{"env.scene.force_limit": 0.15}'
run stress_force060 '{"env.scene.force_limit": 0.60}'
run stress_force100 '{"env.scene.force_limit": 1.00}'
run stress_friction05 '{"env.scene.friction": 0.5}'
run stress_mass130 '{"env.scene.cube_mass": 0.0637}'
run stress_delay70 '{"env.servo_delay_s": 0.070}'
run stress_kp4 '{"env.scene.kp": 4.0}'
# guessed wrist-base box (real geometry not measured yet): 10 mm and 25 mm above the palm top
run stress_wrist10 '{"env.scene.wrist_block_mm": 10.0}'
run stress_wrist25 '{"env.scene.wrist_block_mm": 25.0}'
# corner of the randomisation box: everything bad at once
run stress_worst '{"env.servo_delay_s": 0.070, "env.scene.force_limit": 0.15, "env.scene.friction": 0.5, "env.scene.cube_mass": 0.0637}'
# per-joint force limit in the ratio of the servo torque-limit registers seen in the real2sim dump
# (torque_limit_ram 200/300/500 -> scale 0.4/0.6/1.0), with the strongest joints at 0.30 and at 0.60 N m
run stress_ram_x030 '{"env.force_scale": {"thumb_mcp": 0.4, "thumb_abd": 0.4, "thumb_pip": 0.4, "thumb_dip": 0.4, "index_abd": 0.4, "index_mcp": 1.0, "index_pip": 1.0, "middle_abd": 1.0, "middle_mcp": 1.0, "middle_pip": 0.4, "ring_abd": 0.4, "ring_mcp": 1.0, "ring_pip": 0.4, "pinky_abd": 1.0, "pinky_mcp": 0.4, "pinky_pip": 0.6}}'
run stress_ram_x060 '{"env.force_scale": {"thumb_mcp": 0.4, "thumb_abd": 0.4, "thumb_pip": 0.4, "thumb_dip": 0.4, "index_abd": 0.4, "index_mcp": 1.0, "index_pip": 1.0, "middle_abd": 1.0, "middle_mcp": 1.0, "middle_pip": 0.4, "ring_abd": 0.4, "ring_mcp": 1.0, "ring_pip": 0.4, "pinky_abd": 1.0, "pinky_mcp": 0.4, "pinky_pip": 0.6}, "env.scene.force_limit": 0.6}'
echo ALLDONE
