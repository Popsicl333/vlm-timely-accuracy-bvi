#!/bin/bash
# Progress bar + rough time remaining for scripts/run_all.sh.
# Usage: bash scripts/progress.sh          (once)
#        bash scripts/progress.sh --watch  (refresh every 30 s; Ctrl-C to quit)
cd "$(dirname "$0")/.."
show() {
.venv/bin/python - <<'EOF'
import json, os, statistics, time
from datetime import datetime, timezone
CONFIGS = ["3b-4bit", "3b-8bit", "3b-bf16", "7b-4bit", "7b-8bit"]
JOBS = {"pave": 450, "vqa": 300}
# prior seconds/item (pilot-based guesses), replaced by measured medians as data arrives
PRIOR = {"pave": {"3b-4bit": 3.0, "3b-8bit": 4.5, "3b-bf16": 7.0, "7b-4bit": 5.5, "7b-8bit": 7.6},
         "vqa":  {"3b-4bit": 1.8, "3b-8bit": 2.2, "3b-bf16": 3.0, "7b-4bit": 2.8, "7b-8bit": 3.6}}
OVERHEAD = 1.5  # model load, warm-up, system probes per item (s); rough
done_total, all_total, remaining_s = 0, 0, 0.0
lines = []
ratios = []
for c in CONFIGS:
    for d, n in JOBS.items():
        p = f"results/{c}/{d}.jsonl"
        rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
        k = len(rows)
        if k >= 10:
            med = statistics.median(r["total_s"] for r in rows if r.get("total_s"))
            ratios.append(med / PRIOR[d][c])
        done_total += min(k, n); all_total += n
        lines.append((c, d, k, n))
scale = statistics.median(ratios) if ratios else 1.0
for c, d, k, n in lines:
    p = f"results/{c}/{d}.jsonl"
    per = PRIOR[d][c] * scale
    if k >= 10:
        rows = [json.loads(l) for l in open(p)]
        per = statistics.median(r["total_s"] for r in rows if r.get("total_s"))
    remaining_s += max(n - k, 0) * (per + OVERHEAD)
frac = done_total / all_total
bar = "#" * int(40 * frac) + "-" * (40 - int(40 * frac))
print(f"[{bar}] {100*frac:5.1f}%  {done_total}/{all_total} queries")
h, m = divmod(int(remaining_s / 60), 60)
print(f"estimated time left: ~{h}h {m:02d}m (rough; 7B models are slower)")
for c, d, k, n in lines:
    mark = "done" if k >= n else ("running" if 0 < k < n else "")
    print(f"  {c:8s} {d:4s} {k:3d}/{n} {mark}")
EOF
tail -1 logs/run_all.log 2>/dev/null
pgrep -f run_all.sh >/dev/null && echo "status: RUNNING" || echo "status: not running"
}
if [ "${1:-}" = "--watch" ]; then
  while true; do clear; show; sleep 30; done
else
  show
fi
