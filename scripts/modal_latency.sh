#!/usr/bin/env bash
# Run both Phase 1 latency suites on the Modal GPU (decisions log, 2026-11-27), then pull the DB,
# export + validate all six bundles and write reports/phase1.md. Unattended; never deletes the
# Modal volume. Progress: data/logs/modal_latency.log.
#
# The job restores /checkpoint/mmrag.dump (written when the quality queue finished, before any
# latency run), so all 45 latency runs are measured on the same GPU. The pull then replaces the
# local DB, which drops the M3 latency runs; that DB is kept in data/transfer/mmrag.mac_latency.dump.
#
#   nohup caffeinate -dimsu scripts/modal_latency.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
LOG=data/logs/modal_latency.log
QUEUE_LOG=data/logs/modal_latency_queue.local.log
APP=mmrag-phase1
GPU=${GPU:-L40S}
MAX_STARTS=3
LATENCY=experiments/phase1_latency.yaml,experiments/phase1_latency_d1.yaml
EXPERIMENTS=(phase1-core phase1-d1-full phase1-d1 phase1-rerank-image phase1-latency phase1-latency-d1)
mkdir -p data/logs data/transfer

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
die() { log "STOPPED: $*"; exit 1; }
app_running() {
  modal app list --json 2>/dev/null | python3 -c '
import json, sys
sys.exit(0 if any(a["description"] == sys.argv[1] and a["state"] != "stopped"
                  for a in json.load(sys.stdin)) else 1)' "$APP"
}
summary() { uv run mmrag run experiments/phase1_all.yaml --dry-run 2>&1 | grep -E "^==|runs:"; }
# 0 if no experiment in the local DB has new or unfinished runs.
all_done() { ! summary | grep -E "runs:" | grep -qE " new| running| failed| pending"; }

log "latency runner started (gpu $GPU)"
app_running && die "Modal app $APP is already running; stop it first (modal app stop $APP)"

# Keep the M3 latency results and the earlier pre-pull backup; the pull overwrites before_pull.
if [[ ! -f data/transfer/mmrag.mac_latency.dump ]]; then
  docker compose exec -T postgres pg_dump -U mmrag -d mmrag -Fc > data/transfer/mmrag.mac_latency.dump \
    || die "could not back up the local DB"
  log "local DB (with the M3 latency runs) saved to data/transfer/mmrag.mac_latency.dump"
fi
[[ -f data/transfer/mmrag.before_pull.dump && ! -f data/transfer/mmrag.before_first_pull.dump ]] \
  && mv data/transfer/mmrag.before_pull.dump data/transfer/mmrag.before_first_pull.dump

for (( start = 1; start <= MAX_STARTS; start++ )); do
  log "starting latency suites on Modal (attempt $start/$MAX_STARTS)"
  [[ -f $QUEUE_LOG ]] && mv "$QUEUE_LOG" "$QUEUE_LOG.$(date +%Y%m%d-%H%M%S)"
  # checkpoint-min 0: no pg_dump while timings are being taken (checkpoints after each suite).
  modal run --detach modal_app.py --action queue --gpu "$GPU" \
    --experiments "$LATENCY" --checkpoint-min 0 > "$QUEUE_LOG" 2>&1
  while app_running; do sleep 300; done
  grep -q "QUEUE DONE WITH FAILURES" "$QUEUE_LOG" && log "$(grep 'QUEUE DONE WITH FAILURES' "$QUEUE_LOG")"
  grep -qx "QUEUE DONE" "$QUEUE_LOG" && log "QUEUE DONE"
  log "pulling results"
  scripts/modal_pull.sh >> "$LOG" 2>&1 || die "pull failed"
  if all_done; then log "all runs complete"; break; fi
  (( start == MAX_STARTS )) && { summary >> "$LOG"; die "runs still incomplete after $MAX_STARTS starts"; }
  log "runs remain; restarting (resumes from the last checkpoint)"
done
summary >> "$LOG"

mkdir -p data/bundles
for e in "${EXPERIMENTS[@]}"; do
  rm -rf "data/bundles/$e"
  uv run mmrag export --experiment "$e" --out "data/bundles/$e" >> "$LOG" 2>&1 || die "export $e failed"
  uv run mmrag bundle validate "data/bundles/$e" --gold db >> "$LOG" 2>&1 || die "bundle $e did not validate"
  log "bundle $e exported and validated"
done
uv run mmrag report --experiment phase1-core --plan experiments/phase1.yaml --out reports/phase1.md \
  >> "$LOG" 2>&1 || die "report failed"
log "ALL DONE: reports/phase1.md, bundles in data/bundles/. The Modal volume was kept (delete with: modal volume delete mmrag-data)."
