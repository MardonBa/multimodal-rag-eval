#!/usr/bin/env bash
# Run on the Mac. Dumps the local DB and copies the repo + data/ to a RunPod pod over SSH.
#
#   POD=root@<ip> POD_PORT=<port> scripts/runpod_push.sh
#
# Use the pod's "SSH over exposed TCP" address (not the proxy one; rsync needs real SSH).
# Optional: POD_KEY=~/.ssh/id_ed25519, POD_DIR=/workspace/multimodal-rag-eval.
# /workspace is the pod's volume disk, which survives a pod stop/restart.
set -euo pipefail
: "${POD:?set POD=root@<pod ip>}"
: "${POD_PORT:?set POD_PORT=<pod ssh port>}"
POD_DIR=${POD_DIR:-/workspace/multimodal-rag-eval}
KEY_OPT=${POD_KEY:+-i $POD_KEY}
SSH="ssh -p $POD_PORT $KEY_OPT -o StrictHostKeyChecking=accept-new"

cd "$(dirname "$0")/.."
mkdir -p data/transfer
echo "== dumping local DB"
docker compose exec -T postgres pg_dump -U mmrag -d mmrag -Fc > data/transfer/mmrag.dump
ls -lh data/transfer/mmrag.dump

echo "== copying repo and data to $POD:$POD_DIR"
$SSH "$POD" "mkdir -p $POD_DIR && (command -v rsync >/dev/null || \
  (apt-get update -qq && apt-get install -y -qq rsync >/dev/null))"
# macOS ships openrsync, which lacks --info=progress2; keep to flags both support.
rsync -az -e "$SSH" \
  --exclude .venv --exclude .pytest_cache --exclude .ruff_cache --exclude .hypothesis \
  --exclude __pycache__ --exclude 'data/scratch' --exclude 'data/logs' \
  --exclude .env \
  ./ "$POD:$POD_DIR/"
echo "done. On the pod: cd $POD_DIR && HF_TOKEN=... scripts/runpod_setup.sh"
