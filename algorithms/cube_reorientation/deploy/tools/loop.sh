#!/bin/bash
# Repeated random-goal trials with recording + overlay video; stops when the cube is off the hand or servos are warm.
# usage: tools/loop.sh <n_trials> <seconds> [extra run.py args, e.g. --policy assets/policy_p8.npz]
cd "$(dirname "$0")/.."              # deploy/ folder of the checkout
PY=${PYTHON:-python}
N=$1; SECS=$2; shift 2; EXTRA="$*"
OUT=runs/loop-$(date +%Y%m%d-%H%M%S).txt
echo "loop: $N x ${SECS}s  args: $EXTRA" | tee -a $OUT
NOSTART=0
for i in $(seq 1 $N); do
  if [ "${RECENTER:-0}" = "1" ]; then     # always slide the cube toward the palm centre first
    timeout 60 $PY run.py recenter 2>&1 | grep -E 'ABORT' | tee -a $OUT
  fi
  st=$(timeout 30 $PY tools/cube_status.py 2>/dev/null | tail -1)
  [ -z "$st" ] && sleep 2 && st=$(timeout 30 $PY tools/cube_status.py 2>/dev/null | tail -1)   # camera hiccup: retry once
  echo "cube before trial $i: $st" | tee -a $OUT
  for k in 1 2 3; do
    if echo "$st" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); sys.exit(0 if d.get("on_hand") and d.get("dist_mm",999) < 30 else 1)'; then break; fi   # in the cup and near the centre (start tolerance 35 mm)
    # seen, not fallen (height within 20 mm of the palm centre), at most 55 mm out (further out: leave it, poking dropped it before): curl the fingers to slide it back
    if echo "$st" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); sys.exit(0 if d.get("seen") and d.get("dz_mm",-99) > -20 and d.get("dist_mm",999) < 65 else 1)'; then
      echo "cube off-centre, recentering (try $k)" | tee -a $OUT
      if [ $k = 2 ]; then RC="--mcp-delta 0.9 --pip-delta 0.7"; else RC="--mcp-delta 1.2 --pip-delta -0.4"; fi   # ramp, curl, ramp
      timeout 60 $PY run.py recenter $RC 2>&1 | grep -E 'ABORT' | tee -a $OUT
      st=$(timeout 30 $PY tools/cube_status.py 2>/dev/null | tail -1); echo "cube after recenter: $st" | tee -a $OUT
    fi
  done
  if ! echo "$st" | grep -q '"on_hand": true'; then echo "NEEDS_FIX cube not on the hand" | tee -a $OUT; break; fi
  timeout $((SECS + 240)) $PY run.py live --seconds $SECS --auto-start 2 --start-tol-mm 35 --start-tol-deg 30 --start-any-yaw --record --seed $RANDOM $EXTRA 2>&1 \
    | tr '\r' '\n' | grep -E '^\[' | grep -E 'start:|reached|done|ABORT|Ctrl-C|guard|detour|re-planned' | tee -a $OUT
  L=$(ls -td runs/live-* | head -1); echo "log $L" | tee -a $OUT
  if [ -f $L/steps.npz ]; then
    NOSTART=0
    $PY tools/render_overlay2.py $L >/dev/null 2>&1 && echo "video $L/overlay.mp4" | tee -a $OUT
  else
    NOSTART=$((NOSTART + 1))
    echo "trial $i did not start (cube not in a start pose)" | tee -a $OUT
    if [ $NOSTART -ge 2 ]; then echo "NEEDS_FIX cube not in a start pose twice" | tee -a $OUT; break; fi
  fi
  t=$(timeout 20 $PY run.py check 2>&1 | grep -E '^(thumb|index|middle|ring|pinky)' | awk '{print $8}' | sort -n | tail -1)
  echo "max servo temp: $t C" | tee -a $OUT
  if [ -n "$t" ] && [ "$t" -ge 58 ]; then echo "STOP too warm" | tee -a $OUT; break; fi
done
st=$(timeout 30 $PY tools/cube_status.py 2>/dev/null | tail -1); echo "cube after: $st" | tee -a $OUT
echo "loop done" | tee -a $OUT
