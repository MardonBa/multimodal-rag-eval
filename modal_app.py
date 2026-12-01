"""Run the Phase 1 quality experiments on a Modal GPU (DESIGN.md decisions log, 2026-11-26).

Postgres runs inside the job on local disk; the DB is restored from a dump on the `mmrag-data`
Volume and checkpointed back to it every CHECKPOINT_MIN minutes and at the end. If Modal preempts
or retries the job, it restores the latest checkpoint and the (resumable) runs continue.

Volume layout (`mmrag-data`, mounted at /vol):
    /data/blobs, /data/indexes   MMRAG_DATA_DIR (pushed from the Mac's data/)
    /transfer/mmrag.dump         the Mac DB, pushed by scripts/modal_push.sh
    /checkpoint/mmrag.dump       latest DB checkpoint (preferred over /transfer on start)
    /hf                          Hugging Face cache
    /logs                        one log per experiment

One-time:  modal setup
           modal secret create huggingface HF_TOKEN=hf_...
           scripts/modal_push.sh
Then:      modal run modal_app.py                         # GPU parity check + dry run (~10 min)
           modal run --detach modal_app.py --action queue # the four experiments
           scripts/modal_pull.sh                          # back on the Mac
Options:   --gpu L4|A10|L40S (default L40S), --experiments a.yaml,b.yaml,
           --checkpoint-min N (0: only after each experiment; use for latency suites)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

APP_NAME = "mmrag-phase1"
VOLUME_NAME = "mmrag-data"
VOL = Path("/vol")
REPO = Path("/app")
PGDATA = Path("/tmp/pgdata")
PG_BIN = "/usr/lib/postgresql/16/bin"
PG_PORT = "54329"
CHECKPOINT_MIN = 30
DEFAULT_GPU = "L40S"
# The latency suites stay on the M3 reference machine (decisions log, 2026-11-26).
QUEUE = [
    "experiments/phase1.yaml",
    "experiments/phase1_d1_full.yaml",
    "experiments/phase1_d1.yaml",
    "experiments/phase1_rerank_image.yaml",
]

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "gnupg")
    .run_commands(
        # Postgres 16 + pgvector from the PostgreSQL apt repo (the Mac DB is 16; restoring a
        # dump into an older major version isn't supported).
        "install -d /usr/share/postgresql-common/pgdg",
        "curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc"
        " -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc",
        ". /etc/os-release && echo 'deb [signed-by=/usr/share/postgresql-common/pgdg/"
        "apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt '"
        "\"$VERSION_CODENAME\"'-pgdg main' > /etc/apt/sources.list.d/pgdg.list",
        "mkdir -p /etc/postgresql-common"
        " && echo 'create_main_cluster = false' > /etc/postgresql-common/createcluster.conf",
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq"
        " postgresql-16 postgresql-16-pgvector",
    )
    .uv_sync(groups=["local"])  # the locked deps, incl. torch with CUDA 13 wheels
    .env(
        {
            "PYTHONPATH": str(REPO / "src"),
            "MMRAG_DATA_DIR": str(VOL / "data"),
            "HF_HOME": str(VOL / "hf"),
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        ".",
        str(REPO),
        ignore=[
            ".venv",
            ".git",
            "data",
            "reports",
            ".env",
            "**/__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            ".hypothesis",
            "uv.lock",
            ".claude",
            "web/node_modules",
        ],
    )
)

app = modal.App(APP_NAME, image=image)


# ---------------------------------------------------------------- helpers (run in the container)


def _sh(cmd: list[str], **kw: object) -> None:
    subprocess.run(cmd, check=True, **kw)  # type: ignore[arg-type]


def _as_postgres(cmd: list[str]) -> None:
    _sh(["runuser", "-u", "postgres", "--", *cmd])


def _boot_postgres() -> str:
    """Start Postgres on local disk and restore the newest dump. Returns which dump was used."""
    PGDATA.mkdir(parents=True, exist_ok=True)
    shutil.chown(PGDATA, "postgres", "postgres")
    _as_postgres([f"{PG_BIN}/initdb", "-D", str(PGDATA), "-U", "postgres", "--auth=trust"])
    _as_postgres(
        [
            f"{PG_BIN}/pg_ctl",
            "-D",
            str(PGDATA),
            "-o",
            f"-p {PG_PORT} -k /tmp",
            "-l",
            str(PGDATA / "server.log"),
            "-w",
            "start",
        ]
    )
    psql = ["psql", "-h", "/tmp", "-p", PG_PORT, "-U", "postgres", "-qc"]
    _sh([*psql, "CREATE ROLE mmrag LOGIN PASSWORD 'mmrag' SUPERUSER"])
    _sh([*psql, "CREATE DATABASE mmrag OWNER mmrag"])
    for dump in (VOL / "checkpoint/mmrag.dump", VOL / "transfer/mmrag.dump"):
        if dump.exists():
            print(f"restoring {dump} ({dump.stat().st_size / 1e6:.0f} MB)")
            _sh(
                [
                    "pg_restore",
                    "-h",
                    "/tmp",
                    "-p",
                    PG_PORT,
                    "-U",
                    "mmrag",
                    "-d",
                    "mmrag",
                    "--no-owner",
                    str(dump),
                ]
            )
            return str(dump)
    raise RuntimeError("no dump on the volume: run scripts/modal_push.sh first")


_ckpt_lock = threading.Lock()


def _checkpoint() -> None:
    """pg_dump to the volume atomically, then commit the volume (indexes, HF cache, logs too)."""
    with _ckpt_lock:
        out = VOL / "checkpoint/mmrag.dump"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".dump.tmp")
        _sh(
            [
                "pg_dump",
                "-h",
                "/tmp",
                "-p",
                PG_PORT,
                "-U",
                "mmrag",
                "-d",
                "mmrag",
                "-Fc",
                "-f",
                str(tmp),
            ]
        )
        os.replace(tmp, out)
        vol.commit()
        print(f"{time.strftime('%H:%M:%S')} checkpoint saved ({out.stat().st_size / 1e6:.0f} MB)")


def _checkpoint_loop(stop: threading.Event, minutes: int) -> None:
    while not stop.wait(minutes * 60):
        try:
            _checkpoint()
        except Exception as exc:  # keep running; the next tick or the final checkpoint retries
            print(f"checkpoint failed: {exc!r}")


def _mmrag(args: list[str], log_name: str | None = None) -> int:
    """Run `mmrag ARGS` in the repo, streaming output (and appending it to /vol/logs)."""
    cmd = ["python", "-m", "mmrag.cli.main", *args]
    log = None
    if log_name:
        (VOL / "logs").mkdir(parents=True, exist_ok=True)
        log = (VOL / "logs" / log_name).open("a")
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args)}\n")
    proc = subprocess.Popen(
        cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        if log:
            log.write(line)
    rc = proc.wait()
    if log:
        log.write(f"=== exit {rc}\n")
        log.close()
    return rc


def _summary() -> None:
    out = subprocess.run(
        ["python", "-m", "mmrag.cli.main", "run", "experiments/phase1_all.yaml", "--dry-run"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    for line in (out.stdout + out.stderr).splitlines():
        if line.startswith("==") or "runs:" in line or "artifacts:" in line or "error" in line:
            print(line)


# ---------------------------------------------------------------- Modal functions

_common = dict(
    volumes={str(VOL): vol},
    secrets=[modal.Secret.from_name("huggingface")],
    # No ephemeral_disk request: Modal's minimum is 512 GiB, and local Postgres needs a few GB,
    # which the default container disk covers.
)


@app.function(gpu=DEFAULT_GPU, timeout=60 * 60, **_common)
def parity() -> None:
    """GPU check, CUDA-vs-MPS embedding parity, and a dry run. Saves nothing back."""
    print("restored from", _boot_postgres())
    _sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
    _sh(
        [
            "python",
            "-c",
            "import torch; assert torch.cuda.is_available(), 'no CUDA'; "
            "print('torch', torch.__version__, 'cuda', torch.version.cuda, "
            "torch.cuda.get_device_name(0))",
        ]
    )
    rc = subprocess.run(["python", "scripts/gpu_parity.py"], cwd=REPO).returncode
    _summary()
    vol.commit()  # keep the downloaded model in /vol/hf for the queue
    if rc != 0:
        raise RuntimeError("GPU parity check failed: don't start the queue")
    print('\nParity OK. Expect "18 complete" for phase1-core above, then run --action queue.')


@app.function(
    gpu=DEFAULT_GPU,
    timeout=24 * 60 * 60,
    retries=modal.Retries(max_retries=3, initial_delay=30.0),
    **_common,
)
def queue(experiments: list[str], checkpoint_min: int = CHECKPOINT_MIN) -> None:
    """Run the experiments in order, checkpointing the DB to the volume as it goes.

    checkpoint_min=0 turns off the timed checkpoints (a pg_dump mid-run would skew latency
    timings); the DB is still checkpointed after each experiment and at the end.
    """
    print("restored from", _boot_postgres())
    stop = threading.Event()
    if checkpoint_min > 0:
        ticker = threading.Thread(target=_checkpoint_loop, args=(stop, checkpoint_min), daemon=True)
        ticker.start()
    failed: list[str] = []
    try:
        for exp in experiments:
            rc = _mmrag(["run", exp], log_name=f"{Path(exp).stem}.modal.log")
            if rc != 0:
                failed.append(exp)
            _checkpoint()
    finally:
        stop.set()
        _checkpoint()
    _summary()
    # Not raised: a raise would make Modal retry the whole queue for a deterministic failure.
    # `retries` above is for crashes; preemptions are rescheduled by Modal on their own.
    if failed:
        print(f"QUEUE DONE WITH FAILURES (see /vol/logs; re-run to resume): {failed}")
    else:
        print("QUEUE DONE")


@app.local_entrypoint()
def main(
    action: str = "parity", gpu: str = DEFAULT_GPU, experiments: str = "", checkpoint_min: int = -1
) -> None:
    exps = [e.strip() for e in experiments.split(",") if e.strip()] or QUEUE
    if action == "parity":
        parity.with_options(gpu=gpu).remote()
    elif action == "queue":
        ckpt = CHECKPOINT_MIN if checkpoint_min < 0 else checkpoint_min
        # spawn, not remote: with `modal run --detach` the local client then exits at once.
        # A client blocked on .remote() cancels the call when its connection drops, which
        # killed two long queue runs mid-checkpoint.
        call = queue.with_options(gpu=gpu).spawn(exps, ckpt)
        print(f"queue spawned: {call.object_id}; follow with `modal app logs mmrag-phase1 -f`")
    else:
        raise SystemExit(f"unknown --action {action!r} (parity | queue)")
