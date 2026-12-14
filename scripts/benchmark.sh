#!/bin/sh
# Reproduce the results table in docs/RESULTS.md (about 5 minutes on a laptop; MPC rows are opt-in).
#   sh scripts/benchmark.sh          scripted arms + sweeper
#   MPC=1 sh scripts/benchmark.sh    also the MPC policy (slow: minutes per run)
cd "$(dirname "$0")/.." || exit 1
[ -f .venv/bin/activate ] && . .venv/bin/activate
PY=${PY:-python}
echo "=== Repair mission, scripted, space, seeds 1-30 (panda) and 1-5 (ur5e, xarm7)"
$PY mission.py --robot panda --seeds 30 | grep -E "missions passed"
$PY mission.py --robots ur5e,xarm7 --seeds 5 | grep -E "missions passed"
echo "=== Battery swap, scripted, space, seeds 1-10"
$PY demo.py --robots panda,ur5e,xarm7 --seeds 10 | grep -cE "PASS 1/1" | sed 's/$/ of 30 runs passed/'
echo "=== Space Sweeper, 10 debris, seeds 1-30"
for w in space moon; do
  for p in planner greedy naive; do
    printf "%-8s %-6s " $p $w; $PY sweeper.py --policy $p --world $w --seeds 30 | tail -1
  done
done
if [ -n "$MPC" ]; then
  echo "=== MPC, battery swap, seeds 1-2"
  $PY demo.py --robots panda,xarm7 --physics space,earth --policy mpc --seeds 2
fi
