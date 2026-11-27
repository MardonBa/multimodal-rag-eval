#!/usr/bin/env bash
# Unattended version of scripts/modal_guide.sh steps 4-9 (no prompts). Gates on the parity check;
# never deletes the Modal volume. Progress: data/logs/overnight.log. Run under caffeinate:
#
#   nohup caffeinate -dimsu scripts/modal_overnight.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
LOG=data/logs/overnight.log
PARITY_LOG=data/logs/modal_parity.local.log
QUEUE_LOG=data/logs/modal_queue.local.log
LOCAL_SUMMARY=data/transfer/modal_guide.local_summary.txt
STATE=data/transfer/modal_guide.state
APP=mmrag-phase1
GPU=${GPU:-L40S}
MAX_QUEUE_STARTS=3
EXPERIMENTS=(phase1-core phase1-d1-full phase1-d1 phase1-rerank-image phase1-latency phase1-latency-d1)
QUALITY=(phase1.yaml phase1_d1_full.yaml phase1_d1.yaml phase1_rerank_image.yaml)

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
die() { log "STOPPED: $*"; exit 1; }
app_running() {
  modal app list --json 2>/dev/null | python3 -c '
import json, sys
sys.exit(0 if any(a["description"] == sys.argv[1] and a["state"] != "stopped"
                  for a in json.load(sys.stdin)) else 1)' "$APP"
}
summary() { uv run mmrag run experiments/phase1_all.yaml --dry-run 2>&1 | grep -E "^==|runs:"; }
# 0 if every quality experiment has no new runs left in the local DB.
quality_done() {
  local s; s=$(summary)
  local exp
  for exp in "${QUALITY[@]}"; do
    echo "$s" | awk -v e="experiments/$exp" '$0 ~ "^== " && index($0, e) {f=1; next} f && /runs:/ {print; exit}' \
      | grep -q " new" && return 1
  done
  return 0
}

log "overnight runner started (gpu $GPU)"

# ---- step 4: wait for the parity check already running, then gate on it
while pgrep -f "modal run modal_app.py" >/dev/null && ! pgrep -f "action queue" >/dev/null; do
  sleep 30
done
grep -q "^PASS: worst cosine" "$PARITY_LOG" || die "parity check did not pass; see $PARITY_LOG"
log "$(grep '^PASS' "$PARITY_LOG")"
if ! diff <(grep "runs:" "$LOCAL_SUMMARY") <(grep -E "^\s+runs:" "$PARITY_LOG") >/dev/null; then
  diff <(grep "runs:" "$LOCAL_SUMMARY") <(grep -E "^\s+runs:" "$PARITY_LOG") >> "$LOG"
  die "GPU run counts differ from the Mac's; not starting the queue"
fi
log "parity OK and run counts match the Mac"
echo 4 > "$STATE"

# ---- steps 5-6: run the queue on Modal, restarting from the checkpoint if it stops early
for (( start = 1; start <= MAX_QUEUE_STARTS; start++ )); do
  log "starting queue on Modal (attempt $start/$MAX_QUEUE_STARTS)"
  [[ -f $QUEUE_LOG ]] && mv "$QUEUE_LOG" "$QUEUE_LOG.$(date +%Y%m%d-%H%M%S)"
  echo 5 > "$STATE"
  # --detach: the job keeps running on Modal even if this Mac sleeps or the stream drops.
  modal run --detach modal_app.py --action queue --gpu "$GPU" > "$QUEUE_LOG" 2>&1
  # The local stream can end before the job does (sleep, network); wait on the app itself.
  while app_running; do sleep 300; done
  if grep -q "QUEUE DONE WITH FAILURES" "$QUEUE_LOG"; then
    log "queue finished with failed experiments: $(grep 'QUEUE DONE WITH FAILURES' "$QUEUE_LOG")"
  elif grep -q "QUEUE DONE" "$QUEUE_LOG"; then
    log "QUEUE DONE"; break
  else
    log "queue stopped without QUEUE DONE (stream dropped, preempted past retries, or 24 h limit)"
  fi
  # Ground truth is the checkpoint: pull it and check whether anything is left.
  log "pulling the checkpoint to check progress"
  scripts/modal_pull.sh >> "$LOG" 2>&1 || die "pull failed (local DB unchanged unless the swap ran)"
  echo 7 > "$STATE"
  if quality_done; then log "all quality runs complete"; break; fi
  (( start == MAX_QUEUE_STARTS )) && die "quality runs still incomplete after $MAX_QUEUE_STARTS starts"
  log "runs remain; restarting (resumes from the checkpoint)"
done
echo 6 > "$STATE"

# ---- step 7: pull (skipped if the loop above already pulled the final state)
if [[ $(cat "$STATE") != 7 ]] || ! quality_done; then
  log "pulling results"
  scripts/modal_pull.sh >> "$LOG" 2>&1 || die "pull failed"
fi
quality_done || die "after the pull, quality runs are still incomplete; see the dry run in $LOG"
summary >> "$LOG"
echo 7 > "$STATE"
log "results pulled; local DB replaced (backup: data/transfer/mmrag.before_pull.dump)"

# ---- step 8: latency suites on this Mac
for exp in phase1_latency phase1_latency_d1; do
  log "running experiments/$exp.yaml on the Mac"
  uv run mmrag run "experiments/$exp.yaml" >> "data/logs/$exp.log" 2>&1 \
    || die "$exp failed; re-run: scripts/modal_guide.sh --from 8"
done
echo 8 > "$STATE"
log "latency suites done"

# ---- step 9: bundles + report
mkdir -p data/bundles
for e in "${EXPERIMENTS[@]}"; do
  rm -rf "data/bundles/$e"
  uv run mmrag export --experiment "$e" --out "data/bundles/$e" >> "$LOG" 2>&1 || die "export $e failed"
  uv run mmrag bundle validate "data/bundles/$e" --gold db >> "$LOG" 2>&1 || die "bundle $e did not validate"
  log "bundle $e exported and validated"
done
uv run mmrag report --experiment phase1-core --plan experiments/phase1.yaml --out reports/phase1.md \
  >> "$LOG" 2>&1 || die "report failed"
echo 9 > "$STATE"
log "ALL DONE: reports/phase1.md, bundles in data/bundles/. The Modal volume was kept (delete with: modal volume delete mmrag-data)."
