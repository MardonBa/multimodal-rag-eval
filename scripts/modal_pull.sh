#!/usr/bin/env bash
# Run on the Mac after the Modal queue is done. Downloads the latest DB checkpoint, the BM25
# indexes and the logs from the `mmrag-data` volume, then replaces the local DB (backed up
# first to data/transfer/mmrag.before_pull.dump).
#
#   scripts/modal_pull.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VOLUME=mmrag-data
mkdir -p data/transfer
tmp=$(mktemp -d data/transfer/modal_pull.XXXXXX)

echo "== downloading from Modal volume $VOLUME"
modal volume get --force "$VOLUME" /checkpoint/mmrag.dump "$tmp/mmrag.modal.dump"
modal volume get --force "$VOLUME" /data/indexes "$tmp/"
modal volume get --force "$VOLUME" /logs "$tmp/" || echo "(no logs on the volume)"

# `volume get` of a directory may or may not nest the remote path; find it either way.
idx=$(find "$tmp" -type d -name indexes -print -quit)
[[ -n $idx ]] && rsync -a "$idx/" data/indexes/
logs=$(find "$tmp" -type d -name logs -print -quit)
[[ -n $logs ]] && mkdir -p data/logs && rsync -a "$logs/" data/logs/
mv "$tmp/mmrag.modal.dump" data/transfer/mmrag.modal.dump
rm -rf "$tmp"

scripts/restore_local_db.sh data/transfer/mmrag.modal.dump
echo "done. Next: run the latency suites here, then export + bundle validate."
