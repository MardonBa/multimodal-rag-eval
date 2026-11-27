#!/usr/bin/env bash
# Guided run of the rest of Phase 1 on Modal, start to finish. Re-run it any time: it remembers
# the last finished step (data/transfer/modal_guide.state) and offers to continue from there.
#
#   scripts/modal_guide.sh            # continue where you left off
#   scripts/modal_guide.sh --from 5   # jump to a step
#   scripts/modal_guide.sh --status   # just check on a running queue
#
# Steps:  1 prerequisites      2 Hugging Face secret   3 push data      4 GPU parity check
#         5 start the queue    6 wait for the queue    7 pull results   8 latency suites (Mac)
#         9 bundles + report   10 delete the Modal volume
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/transfer data/logs
STATE=data/transfer/modal_guide.state
QUEUE_LOG=data/logs/modal_queue.local.log
PARITY_LOG=data/logs/modal_parity.local.log
LOCAL_SUMMARY=data/transfer/modal_guide.local_summary.txt
VOLUME=mmrag-data
APP=mmrag-phase1
EXPERIMENTS=(phase1-core phase1-d1-full phase1-d1 phase1-rerank-image phase1-latency phase1-latency-d1)

# ------------------------------------------------------------------ helpers
b=$'\033[1m'; g=$'\033[32m'; y=$'\033[33m'; r=$'\033[31m'; n=$'\033[0m'
say()  { printf '%s\n' "$*"; }
head_() { printf '\n%s== Step %s: %s ==%s\n' "$b" "$1" "$2" "$n"; }
ok()   { printf '%s✓ %s%s\n' "$g" "$*" "$n"; }
warn() { printf '%s! %s%s\n' "$y" "$*" "$n"; }
die()  { printf '%s✗ %s%s\n' "$r" "$*" "$n"; exit 1; }
ask()  { local a; read -r -p "$1 [Y/n] " a; [[ -z $a || $a =~ ^[Yy] ]]; }
confirm_yes() { local a; read -r -p "$1 Type 'yes' to continue: " a; [[ $a == yes ]]; }
done_step() { echo "$1" > "$STATE"; }
last_done() { [[ -f $STATE ]] && cat "$STATE" || echo 0; }
summary() { uv run mmrag run experiments/phase1_all.yaml --dry-run 2>&1 | grep -E "^==|runs:"; }
pg_up() { docker compose exec -T postgres pg_isready -U mmrag -d mmrag >/dev/null 2>&1; }
ensure_pg() {
  pg_up && return 0
  say "Starting local Postgres (docker compose)..."
  docker compose up -d --wait >/dev/null || die "could not start Postgres; is Docker running?"
}
# The table output truncates app names, so read the JSON.
app_running() {
  modal app list --json 2>/dev/null | python3 -c '
import json, sys
apps = json.load(sys.stdin)
sys.exit(0 if any(a["description"] == sys.argv[1] and a["state"] != "stopped" for a in apps) else 1)
' "$APP"
}
has_secret() {
  modal secret list --json 2>/dev/null | python3 -c '
import json, sys
sys.exit(0 if any(s.get("name") == "huggingface" for s in json.load(sys.stdin)) else 1)
'
}
queue_state() {  # running | done | failed | none
  if [[ ! -f $QUEUE_LOG ]]; then echo none
  elif grep -q "QUEUE DONE WITH FAILURES" "$QUEUE_LOG"; then echo "failed"
  elif grep -q "QUEUE DONE" "$QUEUE_LOG"; then echo "done"
  elif app_running; then echo running
  else echo failed
  fi
}

# ------------------------------------------------------------------ steps
step1() {
  head_ 1 "prerequisites"
  command -v modal >/dev/null || die "Modal CLI not found. Install it: brew install modal (or uv tool install modal)"
  command -v uv >/dev/null || die "uv not found: https://docs.astral.sh/uv/"
  command -v docker >/dev/null || die "Docker not found"
  if ! modal profile current >/dev/null 2>&1 || ! modal app list >/dev/null 2>&1; then
    warn "Modal CLI isn't logged in. Opening the login flow..."
    modal setup || die "modal setup failed"
  fi
  ok "Modal CLI logged in (profile: $(modal profile current 2>/dev/null))"
  ensure_pg && ok "local Postgres is up"
  say "Check you have credit: https://modal.com/settings/usage (the Starter plan includes \$30/month)."
  say "From now until step 7, don't start any runs on this Mac: step 7 replaces the local DB."
  ask "Ready to continue?" || exit 0
  done_step 1
}

step2() {
  head_ 2 "Hugging Face secret"
  if has_secret; then
    ok "Modal secret 'huggingface' already exists"
  else
    say "EmbeddingGemma 2 is gated. You need a Hugging Face Read token:"
    say "  1. https://huggingface.co/settings/tokens  -> New token (Read)"
    say "  2. https://huggingface.co/google/embeddinggemma-2  -> accept the license if asked"
    local tok
    read -r -s -p "Paste the token (hidden): " tok; echo
    [[ $tok == hf_* ]] || die "that doesn't look like a Hugging Face token (should start with hf_)"
    modal secret create huggingface "HF_TOKEN=$tok" >/dev/null || die "could not create the secret"
    unset tok
    ok "created Modal secret 'huggingface'"
  fi
  done_step 2
}

step3() {
  head_ 3 "push the DB and data to Modal (about 4.5 GB)"
  ensure_pg
  summary > "$LOCAL_SUMMARY"
  say "Local dry run (the GPU job must report the same):"; sed 's/^/  /' "$LOCAL_SUMMARY"
  if modal volume ls "$VOLUME" /checkpoint >/dev/null 2>&1; then
    warn "The Modal volume already has a checkpoint from an earlier run."
    say "  If that run's results were never pulled, quit now and run: scripts/modal_guide.sh --from 7"
    confirm_yes "Discard that checkpoint and push the current local DB?" || exit 0
    FRESH=1 scripts/modal_push.sh || die "push failed"
  else
    scripts/modal_push.sh || die "push failed"
  fi
  ok "pushed"
  done_step 3
}

step4() {
  head_ 4 "GPU parity check (L40S, about 10-20 min the first time; roughly \$0.50)"
  say "Builds the image (first time only), restores the DB on a GPU, checks torch sees CUDA,"
  say "compares CUDA embeddings with the stored Mac ones, and prints a dry run."
  ask "Run it?" || exit 0
  modal run modal_app.py 2>&1 | tee "$PARITY_LOG"
  local rc=${PIPESTATUS[0]}
  grep -q "^PASS: worst cosine" "$PARITY_LOG" || die "parity check did not pass (rc=$rc). Don't start the queue; see $PARITY_LOG"
  ok "$(grep '^PASS' "$PARITY_LOG")"
  if [[ -f $LOCAL_SUMMARY ]]; then
    if diff <(grep "runs:" "$LOCAL_SUMMARY") <(grep -E "^\s+runs:" "$PARITY_LOG") >/dev/null; then
      ok "GPU job sees the same runs as the Mac (no config hash changed)"
    else
      warn "The GPU job's run counts differ from the Mac's:"
      diff <(grep "runs:" "$LOCAL_SUMMARY") <(grep -E "^\s+runs:" "$PARITY_LOG")
      die "stop here and investigate before running the queue"
    fi
  fi
  done_step 4
}

step5() {
  head_ 5 "start the queue"
  if [[ $(queue_state) == running ]]; then
    warn "a queue is already running; skipping to the wait step"; done_step 5; return
  fi
  say "GPU options: L40S (~\$1.95/h, fastest, default), A10 (~\$1.10/h), L4 (~\$0.80/h, slowest)."
  local gpu; read -r -p "GPU [L40S]: " gpu; gpu=${gpu:-L40S}
  ask "Start phase1, phase1_d1_full, phase1_d1 and phase1_rerank_image on $gpu?" || exit 0
  # A restart appends to the same log; drop an old "QUEUE DONE" so the state reads "running".
  [[ -f $QUEUE_LOG ]] && mv "$QUEUE_LOG" "$QUEUE_LOG.$(date +%Y%m%d-%H%M%S)"
  echo "=== $(date) start --gpu $gpu" > "$QUEUE_LOG"
  nohup modal run --detach modal_app.py --action queue --gpu "$gpu" >> "$QUEUE_LOG" 2>&1 &
  say "Starting (about 1 min)..."
  sleep 45
  if grep -qE "Traceback|Error:|failed" "$QUEUE_LOG" || ! app_running; then
    tail -20 "$QUEUE_LOG"; die "the queue failed to start"
  fi
  ok "queue started on Modal (detached: it keeps running if you close this terminal or the laptop)"
  say "Logs: $QUEUE_LOG on this Mac, or Modal dashboard -> Apps -> $APP"
  done_step 5
}

step6() {
  head_ 6 "wait for the queue"
  case $(queue_state) in
    done)
      ok "QUEUE DONE"; grep -E "^\s*==|runs:" "$QUEUE_LOG" | tail -14; done_step 6 ;;
    running)
      say "Still running. Latest output:"; grep -vE "Loading weights|^\s*$" "$QUEUE_LOG" | tail -8
      local ck; ck=$(grep "checkpoint saved" "$QUEUE_LOG" | tail -1)
      [[ -n $ck ]] && say "Last checkpoint: $ck"
      say ""
      say "Check back later with: scripts/modal_guide.sh --status"
      say "Speed check: the first embedding build should be well above the Mac's 0.3-0.55 items/s."
      exit 0 ;;
    failed)
      warn "The queue stopped without finishing (preempted past its retries, the 24 h limit, or a failed experiment)."
      grep -E "FAILURES|Error|Traceback" "$QUEUE_LOG" | tail -5
      say "Every run resumes from the last checkpoint, so restarting is safe."
      if ask "Restart the queue now?"; then done_step 4; step5; exit 0; fi
      exit 1 ;;
    none) die "no queue log found; run step 5 first (scripts/modal_guide.sh --from 5)" ;;
  esac
}

step7() {
  head_ 7 "pull the results back to this Mac"
  ensure_pg
  say "This downloads the final checkpoint and REPLACES the local mmrag DB."
  say "The current local DB is backed up first to data/transfer/mmrag.before_pull.dump."
  confirm_yes "Replace the local DB with the Modal results?" || exit 0
  scripts/modal_pull.sh || die "pull failed (the local DB is unchanged unless the swap step ran)"
  ok "pulled. The four quality experiments should show 0 new runs above."
  done_step 7
}

step8() {
  head_ 8 "latency suites on the M3 (this Mac)"
  say "These measure the reference machine, so they run here. Expect several hours"
  say "(phase1_latency_d1 runs d1-2B on 20 queries per dataset). Both resume if interrupted."
  ask "Run them now?" || { say "Skipped. Run this step later with: scripts/modal_guide.sh --from 8"; exit 0; }
  uv run mmrag run experiments/phase1_latency.yaml || die "phase1_latency failed; re-run step 8 to resume"
  uv run mmrag run experiments/phase1_latency_d1.yaml || die "phase1_latency_d1 failed; re-run step 8 to resume"
  ok "latency suites done"
  done_step 8
}

step9() {
  head_ 9 "export + validate bundles, generate the report"
  local e
  for e in "${EXPERIMENTS[@]}"; do
    say "-- $e"
    rm -rf "data/bundles/$e"
    uv run mmrag export --experiment "$e" --out "data/bundles/$e" || die "export of $e failed"
    uv run mmrag bundle validate "data/bundles/$e" --gold db || die "bundle $e did not validate"
  done
  uv run mmrag report --experiment phase1-core --plan experiments/phase1.yaml --out reports/phase1.md \
    || die "report failed"
  ok "bundles in data/bundles/, report at reports/phase1.md"
  say "Still to do by hand: the bge re-run of run 28 for the determinism check, and the"
  say "evidence in docs/IMPLEMENTATION.md §5."
  done_step 9
}

step10() {
  head_ 10 "delete the Modal volume"
  say "The results are in the local DB now; the volume only costs storage."
  if confirm_yes "Permanently delete Modal volume '$VOLUME' (cannot be undone)?"; then
    modal volume delete "$VOLUME" --yes 2>/dev/null || modal volume delete "$VOLUME"
    ok "deleted"
  else
    say "Kept. Delete later with: modal volume delete $VOLUME"
  fi
  done_step 10
  ok "All done."
}

# ------------------------------------------------------------------ main
start=$(( $(last_done) + 1 ))
case "${1:-}" in
  --status) step6; exit 0 ;;
  --from) start=${2:?usage: --from <step>} ;;
  -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
  "") ;;
  *) die "unknown option $1 (see --help)" ;;
esac
if (( start > 10 )); then
  ok "All steps are done. Use --from <n> to redo one."; exit 0
fi
if (( start > 1 )) && [[ -z ${2:-} ]]; then
  say "Last finished step: $((start - 1)). Continuing at step $start."
fi
for (( i = start; i <= 10; i++ )); do "step$i"; done
