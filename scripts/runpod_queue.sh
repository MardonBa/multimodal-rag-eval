#!/usr/bin/env bash
# Run on the GPU pod (inside tmux). The quality part of Phase 1, one experiment per process.
# Every `mmrag run` resumes, so re-run this after an interruption.
#
# The latency suites (phase1_latency*.yaml) are left out on purpose: they measure the M3
# reference machine and run on the Mac after the results are pulled back.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"
mkdir -p data/logs
log=data/logs/gpu_queue.log
run() {
  echo "$(date) START $1" >> "$log"
  uv run mmrag run "$1" >> "data/logs/$(basename "$1" .yaml).gpu.log" 2>&1
  echo "$(date) END rc=$? $1" >> "$log"
}
run experiments/phase1.yaml             # no rerank + bge, all queries (incl. captions)
run experiments/phase1_d1_full.yaml     # finance_en + SciFact d1-2B, all queries
run experiments/phase1_d1.yaml          # industrial + pharma d1-2B, 100-query sample
run experiments/phase1_rerank_image.yaml
echo "$(date) QUEUE DONE" >> "$log"
uv run mmrag run experiments/phase1_all.yaml --dry-run 2>&1 | grep -E "^==|runs:" >> "$log"
