#!/bin/bash
# Final comparison (planner task, 60 s). usage: compare.sh OUTDIR TAG=CKPT [TAG=CKPT ...] ; set SKIP_STD=tag to skip the standard tests for a tag
cd "$(dirname "$0")/.."
P=params/hand_20261130
OUT=$1; shift; mkdir -p $OUT
RAM="{\"thumb_mcp\": 0.4, \"thumb_abd\": 0.4, \"thumb_pip\": 0.4, \"thumb_dip\": 0.4, \"index_abd\": 0.4, \"index_mcp\": 1.0, \"index_pip\": 1.0, \"middle_abd\": 1.0, \"middle_mcp\": 1.0, \"middle_pip\": 0.4, \"ring_abd\": 0.4, \"ring_mcp\": 1.0, \"ring_pip\": 0.4, \"pinky_abd\": 1.0, \"pinky_mcp\": 0.4, \"pinky_pip\": 0.6}"
# identical test conditions for every candidate (undo any training-only randomisation stored in the checkpoint config)
STD="\"env.force_joint_spread\": 1.0, \"env.force_range\": [0.15, 0.6]"
ev() { python scripts/eval_planner.py --checkpoint $CK --params $P --seconds 60 --out $OUT --tag ${T}_$1 --worlds $2 --randomize $3 --seed $4 --set "$5" > $OUT/${T}_$1.log 2>&1; echo "done $T $1 $(date +%T)"; }
for tc in "$@"; do
  T=${tc%%=*}; CK=${tc#*=}
  if [ "$SKIP_STD" != "$T" ]; then
    ev rand_s30000 2048 1.0 30000 "{$STD}"
    ev rand_s31000 2048 1.0 31000 "{$STD}"
    ev nom 2048 0.0 30000 "{$STD}"
    ev force100 1024 1.0 32000 "{\"env.force_joint_spread\": 1.0, \"env.force_range\": [1.0, 1.0]}"
  fi
  ev ram_x060 1024 1.0 32000 "{\"env.force_joint_spread\": 1.0, \"env.force_scale\": $RAM, \"env.force_range\": [0.6, 0.6]}"
  ev ram_x030 1024 1.0 32000 "{\"env.force_joint_spread\": 1.0, \"env.force_scale\": $RAM, \"env.force_range\": [0.3, 0.3]}"
done
echo ALLDONE
