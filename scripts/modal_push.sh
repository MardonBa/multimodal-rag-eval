#!/usr/bin/env bash
# Run on the Mac. Uploads the local DB dump and data/{blobs,indexes} to the `mmrag-data` Modal
# Volume used by modal_app.py.
#
#   scripts/modal_push.sh            # refuses if the volume already has a checkpoint
#   FRESH=1 scripts/modal_push.sh    # delete the volume's checkpoint and start from this dump
#
# The job restores /checkpoint/mmrag.dump in preference to /transfer/mmrag.dump, so an old
# checkpoint would silently win over a new push; hence the FRESH guard.
set -euo pipefail
cd "$(dirname "$0")/.."
VOLUME=mmrag-data

modal volume create "$VOLUME" 2>/dev/null || true
if modal volume ls "$VOLUME" /checkpoint >/dev/null 2>&1; then
  if [[ "${FRESH:-}" != 1 ]]; then
    echo "error: $VOLUME already has /checkpoint (a previous Modal run's DB)." >&2
    echo "  Pull it first (scripts/modal_pull.sh), or start over with FRESH=1." >&2
    exit 1
  fi
  echo "== FRESH=1: deleting /checkpoint from $VOLUME"
  modal volume rm -r "$VOLUME" /checkpoint
fi

mkdir -p data/transfer
echo "== dumping local DB"
docker compose exec -T postgres pg_dump -U mmrag -d mmrag -Fc > data/transfer/mmrag.dump
ls -lh data/transfer/mmrag.dump

echo "== uploading to Modal volume $VOLUME (about 4.5 GB the first time)"
modal volume put --force "$VOLUME" data/transfer/mmrag.dump /transfer/mmrag.dump
modal volume put --force "$VOLUME" data/blobs /data/blobs
modal volume put --force "$VOLUME" data/indexes /data/indexes
echo "done. Next: modal run modal_app.py   (GPU parity check + dry run)"
