#!/usr/bin/env bash
# Run on the RunPod pod (Ubuntu 22.04/24.04 image, as root) from the repo copied by
# scripts/runpod_push.sh. Idempotent: safe to re-run after a pod restart.
#
#   HF_TOKEN=hf_... scripts/runpod_setup.sh
#
# 1. Postgres 16 + pgvector on port 54329 (pods can't run docker compose), data on /workspace
# 2. restores data/transfer/mmrag.dump (first run only)
# 3. uv + `uv sync`, migrate, doctor
# 4. checks torch sees the GPU and that CUDA embeddings match the stored MPS ones
set -euo pipefail
cd "$(dirname "$0")/.."
export DEBIAN_FRONTEND=noninteractive
PGDATA=${PGDATA:-/workspace/pgdata}
PG_BIN=/usr/lib/postgresql/16/bin
PORT=54329

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "warning: HF_TOKEN not set; EmbeddingGemma 2 is gated and may fail to download" >&2
fi

echo "== [1/4] Postgres 16 + pgvector"
if [[ ! -x $PG_BIN/postgres ]]; then
  apt-get update -qq
  apt-get install -y -qq curl ca-certificates gnupg lsb-release sudo rsync tmux >/dev/null
  install -d /usr/share/postgresql-common/pgdg
  curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
    -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc
  echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] \
https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" \
    > /etc/apt/sources.list.d/pgdg.list
  apt-get update -qq
  # Don't let the package create and start its own cluster on 5432.
  mkdir -p /etc/postgresql-common
  echo "create_main_cluster = false" > /etc/postgresql-common/createcluster.conf
  apt-get install -y -qq postgresql-16 postgresql-16-pgvector >/dev/null
fi
fresh_cluster=0
if [[ ! -f $PGDATA/PG_VERSION ]]; then
  mkdir -p "$PGDATA" && chown postgres:postgres "$PGDATA"
  sudo -u postgres $PG_BIN/initdb -D "$PGDATA" -U postgres --auth=trust >/dev/null
  fresh_cluster=1
fi
if ! sudo -u postgres $PG_BIN/pg_ctl -D "$PGDATA" status >/dev/null 2>&1; then
  sudo -u postgres $PG_BIN/pg_ctl -D "$PGDATA" -o "-p $PORT -k /tmp" -l "$PGDATA/server.log" -w start
fi
if [[ $fresh_cluster == 1 ]]; then
  psql -h /tmp -p $PORT -U postgres -qc "CREATE ROLE mmrag LOGIN PASSWORD 'mmrag' SUPERUSER"
  psql -h /tmp -p $PORT -U postgres -qc "CREATE DATABASE mmrag OWNER mmrag"
  if [[ -f data/transfer/mmrag.dump ]]; then
    echo "   restoring data/transfer/mmrag.dump"
    pg_restore -h /tmp -p $PORT -U mmrag -d mmrag --no-owner data/transfer/mmrag.dump
  else
    echo "warning: no data/transfer/mmrag.dump; starting from an empty DB" >&2
  fi
fi

echo "== [2/4] uv + dependencies"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen

echo "== [3/4] migrate + doctor"
uv run mmrag db migrate
uv run mmrag doctor

echo "== [4/4] GPU checks"
uv run python -c "import torch; assert torch.cuda.is_available(), 'torch sees no CUDA GPU (driver too old for CUDA 13?)'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
uv run python scripts/gpu_parity.py
uv run mmrag run experiments/phase1_all.yaml --dry-run 2>&1 | grep -E "^==|configs:|runs:|artifacts:"
cat <<'EOF'

Setup OK. Expect phase1-core to show "18 complete" above (same hashes as the Mac).
Start the queue in tmux so it survives SSH disconnects:
  tmux new -s q 'scripts/runpod_queue.sh'
EOF
