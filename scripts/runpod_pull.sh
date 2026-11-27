#!/usr/bin/env bash
# Run on the Mac after the pod queue is done. Replaces the local DB with the pod's and copies
# data/ back. The local DB is backed up first (data/transfer/mmrag.before_pull.dump).
#
#   POD=root@<ip> POD_PORT=<port> scripts/runpod_pull.sh
set -euo pipefail
: "${POD:?set POD=root@<pod ip>}"
: "${POD_PORT:?set POD_PORT=<pod ssh port>}"
POD_DIR=${POD_DIR:-/workspace/multimodal-rag-eval}
KEY_OPT=${POD_KEY:+-i $POD_KEY}
SSH="ssh -p $POD_PORT $KEY_OPT"

cd "$(dirname "$0")/.."
echo "== dumping pod DB"
$SSH "$POD" "cd $POD_DIR && pg_dump -h /tmp -p 54329 -U mmrag -d mmrag -Fc > data/transfer/mmrag.pod.dump"
rsync -az -e "$SSH" \
  --exclude 'transfer/mmrag.dump' --exclude 'transfer/mmrag.before_pull.dump' \
  "$POD:$POD_DIR/data/" data/

scripts/restore_local_db.sh data/transfer/mmrag.pod.dump
echo "done. Next: run the latency suites here, then export + bundle validate."
