#!/bin/bash
# Full counted benchmark: 5 configs x (PAVE incl. 50x3 repeats, then VQAv2).
# Usage (from repo root, on AC power, other apps closed):  bash scripts/run_all.sh
# Resumable: re-running skips (id, rep) rows already in results/<config>/<data>.jsonl.
# The runner pauses itself whenever the Mac is on battery (no --allow-battery here).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CONFIGS=(3b-4bit 3b-8bit 3b-bf16 7b-4bit 7b-8bit)
mkdir -p logs
LOG=logs/run_all.log
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# Keep the display, idle, disk and system awake for as long as this script runs.
if [ -z "${CAFFEINATED:-}" ]; then
  export CAFFEINATED=1
  exec caffeinate -dimsu bash "$0" "$@"
fi

echo "$(ts) run_all start (pid $$)" | tee -a "$LOG"
for cfg in "${CONFIGS[@]}"; do
  # 1) Download weights at the pinned revision BEFORE anything is timed.
  echo "$(ts) [$cfg] download/verify weights" | tee -a "$LOG"
  $PY - "$cfg" <<'PYEOF'
import sys, yaml
from huggingface_hub import snapshot_download
m = yaml.safe_load(open("configs/models.yaml"))["models"][sys.argv[1]]
print(snapshot_download(m["repo"], revision=m["revision"]))
PYEOF

  # 2) Timed runs.
  echo "$(ts) [$cfg] START pave" | tee -a "$LOG"
  $PY scripts/run_bench.py --config "$cfg" --data pave --items data/pave_sample.jsonl \
      --out "results/$cfg/pave.jsonl" --warmup 5 --repeat-ids data/repeat_ids_pave.txt
  echo "$(ts) [$cfg] END pave" | tee -a "$LOG"

  echo "$(ts) [$cfg] START vqa" | tee -a "$LOG"
  $PY scripts/run_bench.py --config "$cfg" --data vqa --items data/vqa_sample.jsonl \
      --out "results/$cfg/vqa.jsonl" --warmup 5
  echo "$(ts) [$cfg] END vqa" | tee -a "$LOG"
done
echo "$(ts) run_all done" | tee -a "$LOG"
