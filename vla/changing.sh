#!/bin/bash
# Part 3: the delay changes during a recording. Waits for two_days.sh, uses the same task, then
# trains and tests one condition after another. Safe to start again: finished work is skipped.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
PY=.venv/bin/python
say() { echo "$(date '+%m-%d %H:%M') $*"; }
until grep -q "TWO DAYS DONE" two_days.log; do sleep 60; done
TASK=$(grep -oE "task for the repair test: (can|square)" two_days.log | tail -1 | awk '{print $NF}')
[ -z "$TASK" ] && { say "STOP: no task found in two_days.log"; exit 1; }
say "task for part 3: $TASK"

JOBS=(ch_deleted:0 ch_first:0 ch_path:0
      ch_deleted:1 ch_first:1 ch_path:1
      ch_deleted:2 ch_first:2 ch_path:2)

make_set() { # condition:seed
  local c=${1%:*} s=${1#*:}
  local dir=sets/${TASK}_${c}_$s
  [ -f "$dir/info.json" ] && return 0
  rm -rf "$dir"
  nice $PY make_changing.py $TASK $c $s > "logs/data_${TASK}_${c}_$s.log" 2>&1
}

make_set "${JOBS[0]}"
for n in "${!JOBS[@]}"; do
  c=${JOBS[$n]%:*}; s=${JOBS[$n]#*:}
  set=${TASK}_${c}_$s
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
say "PART 3 DONE"
