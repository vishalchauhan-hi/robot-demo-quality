#!/bin/bash
# Make the data, train, test: first Can, then Square. Safe to start again after an interruption.
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python
mkdir -p logs
say() { echo "$(date '+%m-%d %H:%M') $*"; }

make_set() { # task, workers
  local set=$1_clean
  while pgrep -f "^[^ ]*python make_data.py $1" > /dev/null; do sleep 20; done
  [ -f "sets/$set/recordings.json" ] && return 0
  rm -rf "sets/$set"
  nice $PY make_data.py "$1" --workers "$2" > "logs/data_$1.log" 2>&1
}

[ -f sets/square_clean/recordings.json ] || SQUARE_LATER=1
for task in can square; do
  set=${task}_clean
  make_set $task 22 || { say "STOP: data $task"; exit 1; }
  { $PY check_render.py $task && $PY check_logic.py $task $set; } > "logs/check_$task.log" 2>&1 || { say "STOP: check $task"; exit 1; }
  grep -aE "largest|solve|frames in" "logs/check_$task.log"
  say "data ready and checked: $task"
  if [ $task = can ] && [ -n "$SQUARE_LATER" ]; then make_set square 12 & fi
  for try in 1 2 3; do
    $PY train.py $set >> "logs/train_$task.log" 2>&1 && break
    say "training $task stopped early (try $try)"
    [ $try = 3 ] && { say "STOP: training $task"; exit 1; }
    sleep 30
  done
  say "trained: $task"
  $PY test_model.py $task "runs/${set}_s0/checkpoints/last" > "logs/test_$task.log" 2>&1 || { say "STOP: test $task"; exit 1; }
  grep -a SCORE "logs/test_$task.log"
done
say "ALL DONE"
