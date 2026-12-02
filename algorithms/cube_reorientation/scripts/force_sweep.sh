#!/bin/bash
# force limit fixed at X, everything else randomised (randomize 1.0), 1024 worlds, 60 s
cd "$(dirname "$0")/.."
P=params/hand_20261130
CK=$1; OUT=$2; shift 2
for f in "$@"; do
  python scripts/eval_planner.py --checkpoint $CK --params $P --worlds 1024 --seconds 60 --randomize 1.0 --seed 32000 --tag fsweep_$f --out $OUT --set "{\"env.force_range\": [$f, $f]}" > /dev/null 2>&1
  echo "done $f $(date +%T)"
done
echo ALLDONE
