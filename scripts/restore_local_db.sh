#!/usr/bin/env bash
# Replace the local (docker compose) mmrag DB with a pg_dump -Fc file, safely:
# back up the current DB, restore into a scratch DB, and swap only if the restore succeeded.
#
#   scripts/restore_local_db.sh data/transfer/mmrag.pod.dump
#
# Used by runpod_pull.sh and modal_pull.sh. Backup: data/transfer/mmrag.before_pull.dump
set -euo pipefail
dump=${1:?usage: restore_local_db.sh <dump file>}
[[ -s $dump ]] || { echo "error: $dump is missing or empty" >&2; exit 1; }
cd "$(dirname "$0")/.."
mkdir -p data/transfer
dc="docker compose exec -T postgres"

echo "== backing up local DB to data/transfer/mmrag.before_pull.dump"
$dc pg_dump -U mmrag -d mmrag -Fc > data/transfer/mmrag.before_pull.dump

echo "== restoring $dump into mmrag_restore"
$dc dropdb -U mmrag --if-exists mmrag_restore
$dc createdb -U mmrag mmrag_restore
$dc pg_restore -U mmrag -d mmrag_restore --no-owner < "$dump"

echo "== swapping mmrag_restore -> mmrag"
$dc psql -U mmrag -d postgres -qc "DROP DATABASE mmrag WITH (FORCE)" \
  -c "ALTER DATABASE mmrag_restore RENAME TO mmrag"
uv run mmrag run experiments/phase1_all.yaml --dry-run 2>&1 | grep -E "^==|runs:"
