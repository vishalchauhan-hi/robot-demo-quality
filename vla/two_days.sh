#!/bin/bash
# The repair test. Waits for night.sh, picks the task by a rule fixed in advance, then trains and
# tests one condition after another. Safe to start again: finished work is skipped.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
PY=.venv/bin/python
say() { echo "$(date '+%m-%d %H:%M') $*"; }
until grep -q "ALL DONE" night.log; do
  tail -1 night.log 2>/dev/null | grep -q "STOP" && { say "STOP: night.sh had a problem"; exit 1; }
  sleep 60
done

TASK=$($PY - <<'P'
import json
best = {}
for line in open("scores.jsonl"):
    s = json.loads(line)
    if s["checkpoint"].endswith("020000") and "_clean_s0" in s["checkpoint"]:
        best[s["task"]] = s["success"]
# Square if the healthy model manages at least 25%, otherwise Can, otherwise stop.
print(next((t for t in ("square", "can") if best.get(t, 0) >= 0.25), "none"))
P
)
[ "$TASK" = none ] && { say "STOP: the healthy models score below 25%, so a comparison would say little"; exit 1; }
say "task for the repair test: $TASK"

JOBS=(left_in:0 deleted:0 repaired:0
      clean:1 left_in:1 deleted:1 repaired:1
      clean:2 left_in:2 deleted:2 repaired:2)

make_set() { # condition:seed
  local c=${1%:*} s=${1#*:}
  [ "$c" = clean ] && return 0
  local dir=sets/${TASK}_${c}_$s
  [ -f "$dir/info.json" ] && return 0
  rm -rf "$dir"
  nice $PY make_condition.py $TASK $c $s > "logs/data_${TASK}_${c}_$s.log" 2>&1
}

make_set "${JOBS[0]}"
for n in "${!JOBS[@]}"; do
  c=${JOBS[$n]%:*}; s=${JOBS[$n]#*:}
  set=${TASK}_${c}_$s; [ "$c" = clean ] && set=${TASK}_clean
  run=runs/${set}_s$s
  grep -q "\"$run/checkpoints/020000\"" scores.jsonl && continue
  wait # for the set of this job, made during the previous one
  make_set "${JOBS[$n]}" || { say "STOP: data $set"; exit 1; }
  [ $((n + 1)) -lt ${#JOBS[@]} ] && make_set "${JOBS[$((n + 1))]}" &
  for try in 1 2 3; do
    $PY train.py $set --seed $s >> "logs/train_${set}_s$s.log" 2>&1 && break
    say "training $set stopped early (try $try)"
    [ $try = 3 ] && { say "STOP: training $set"; exit 1; }
    sleep 30
  done
  $PY test_model.py $TASK $run/checkpoints/last > "logs/test_${set}_s$s.log" 2>&1 || { say "STOP: test $set"; exit 1; }
  say "$set seed $s: $(grep -aoE "'success': [0-9.]+" "logs/test_${set}_s$s.log")"
done
say "TWO DAYS DONE"
