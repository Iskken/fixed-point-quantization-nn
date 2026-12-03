#!/usr/bin/env bash
# The exact staircase at 4/4 with the learning rate divided by alpha^2 (p = 2), PLAN.md "p = 2 at 4/4".
# Closes a gap: at 4/4 only p = 1 was tried (C1-C2 in explore.py), because those runs were fixed before p = 2 won
# at 2/2. These two runs are C1-C2 with p = 2 instead of p = 1, everything else identical: seed 0, 120 epochs,
# the tuned 4/4 shape (alpha_end 3, beta 2, exact backward), cosine, lr_q 1e-5, weight decay 1e-4.
# Group "explore": the test set is never evaluated.
#
# Run from the repository root:
#   start:   setsid nohup bash piecewise_nonlinearity/run_lrpow2_4w4a.sh > /dev/null 2>&1 < /dev/null &
#   watch:   tail -f piecewise_nonlinearity/results/raw/qat/lrpow2_4w4a.log
#   stop:    pkill -f "run_lrpow2_4w4a|piecewise_nonlinearity\.train_qat"
#   resume:  start it again: a finished run is skipped, an interrupted one continues from its last checkpoint
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
RAW=piecewise_nonlinearity/results/raw/qat
LOG=$RAW/lrpow2_4w4a.log
RESULTS=piecewise_nonlinearity/results/qat/explore
COMMON=(--group explore --method piecewise --bits 4/4 --seed 0 --epochs 120
        --alpha-end 3 --beta 2 --lr-alpha-power 2)
mkdir -p "$RAW/explore"

if pgrep -f "piecewise_nonlinearity\.(train_qat|train_float|train_layerwise|tune|fresh_seeds|explore)" > /dev/null; then
  echo "$(date '+%F %T') not started: another training job is running" | tee -a "$LOG"
  exit 1
fi

echo "$(date '+%F %T') start: exact staircase at 4/4 with p = 2 (lr 3e-4, 1e-3)" >> "$LOG"
for lr in 3e-4 1e-3; do
  name="piecewise_w4a4_lr${lr}_lrq1e-5_wd1e-4_a3b2-exact-r0.5-lrpow2_e120_s0"
  if [ -f "$RESULTS/$name.json" ]; then
    echo "$(date '+%F %T') skip  $name (finished)" >> "$LOG"
    continue
  fi
  echo "$(date '+%F %T') run   $name" >> "$LOG"
  $PY -m piecewise_nonlinearity.train_qat "${COMMON[@]}" --lr "$lr" >> "$RAW/explore/$name.out" 2>&1
  code=$?
  if [ "$code" -gt 128 ]; then echo "$(date '+%F %T') stopped by a signal" >> "$LOG"; exit 0; fi
  if [ -f "$RESULTS/$name.json" ]; then
    $PY -c "import json,sys; d=json.load(open(sys.argv[1])); f=d['final']; print(f\"$(date '+%F %T') done  $name: val after re-estimation {f['val_acc_reest']:.2f}, with S {f.get('val_acc_soft') or 0:.2f}\" + (f\"  FAILED: {d.get('failure')}\" if d.get('failed') else ''))" "$RESULTS/$name.json" >> "$LOG"
  else
    echo "$(date '+%F %T') $name did not finish (exit $code); see $RAW/explore/$name.out" >> "$LOG"
  fi
done
echo "$(date '+%F %T') finished: p = 2 at 4/4" >> "$LOG"
