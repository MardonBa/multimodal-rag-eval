"""caption_pages: resumability, idempotency, kill-and-resume, quota pausing, export/import."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, make_url, text

from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import load_settings
from mmrag.db import engine as db
from mmrag.enrich import (
    QuotaGate,
    caption_config_hash,
    caption_pages,
    export_captions,
    import_captions,
)
from mmrag.enrich.cli import MuseCaptioner
from mmrag.enrich.precomputed import PrecomputedCaptioner
from mmrag.interfaces.fakes import FakeCaptioner
from mmrag.interfaces.types import CaptionResult, CaptionTarget
from tests.integration.conftest import _admin_engine  # pyright: ignore[reportPrivateUsage]
from tests.unit.test_enrich_fakes import (
    fake_muse_calls,
    ingest_images,
    install_fake_muse,
)
from tests.unit.test_enrich_quota import FakeClock

pytestmark = pytest.mark.integration


@pytest.fixture()
def blobs(tmp_path: Path) -> BlobStore:
    return BlobStore(tmp_path / "blobs")


def slug() -> str:
    return f"enrich_{uuid.uuid4().hex[:8]}"


def enrichment_rows(engine: Engine, ds: int, config_hash: str | None = None) -> list[Any]:
    sql = (
        "SELECT e.target_id, e.text, e.config_hash, e.model_id, e.metadata FROM enrichment e"
        " JOIN page p ON p.id = e.target_id JOIN document d ON d.id = p.document_id"
        " WHERE d.dataset_id = :d AND (CAST(:h AS text) IS NULL OR e.config_hash = :h)"
    )
    with engine.connect() as conn:
        return list(conn.execute(text(sql), {"d": ds, "h": config_hash}).all())


class CountingCaptioner(FakeCaptioner):
    """Fake captioner recording which images it captioned (thread-safe)."""

    def __init__(self, fail_on: set[str] | None = None) -> None:
        self.completed: Counter[str] = Counter()
        self.lock = threading.Lock()
        self.fail_on = fail_on or set()

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        if target.target_id in self.fail_on:
            raise RuntimeError("simulated failure")
        res = super().caption(target, prompt)
        with self.lock:
            self.completed[target.target_id] += 1
        return res


def test_caption_pages_basic_and_idempotent(engine: Engine, blobs: BlobStore) -> None:
    ds = ingest_images(engine, blobs, slug(), 12)
    cap = CountingCaptioner()
    rep = caption_pages(engine, blobs, ds, cap, "brief_v1", concurrency=3)
    assert (rep.total, rep.cached, rep.captioned, rep.failed) == (12, 0, 12, 0)
    rows = enrichment_rows(engine, ds)
    assert len(rows) == 12
    assert {r.config_hash for r in rows} == {caption_config_hash(cap, "brief_v1")}
    assert rep.config_hash == caption_config_hash(cap, "brief_v1")
    with engine.connect() as conn:
        kinds = conn.execute(
            text("SELECT DISTINCT kind, prompt_version FROM enrichment WHERE config_hash = :h"),
            {"h": rep.config_hash},
        ).all()
    assert [tuple(k) for k in kinds] == [("caption", "brief_v1")]

    again = caption_pages(engine, blobs, ds, cap, "brief_v1", concurrency=3)
    assert (again.cached, again.captioned) == (12, 0)
    assert sum(cap.completed.values()) == 12 and max(cap.completed.values()) == 1

    other = caption_pages(engine, blobs, ds, cap, "dense_v1", concurrency=3)  # new config
    assert other.captioned == 12 and len(enrichment_rows(engine, ds)) == 24


def test_limit_page_ids_and_failures(engine: Engine, blobs: BlobStore) -> None:
    ds = ingest_images(engine, blobs, (s := slug()), 8)
    cap = CountingCaptioner(fail_on={f"{s}-p002"})
    rep = caption_pages(engine, blobs, ds, cap, "brief_v1", concurrency=2, limit=5)
    assert rep.captioned == 4 and rep.failed == 1 and len(rep.failures) == 1
    # failed page is picked up by the next run once the captioner recovers
    cap.fail_on.clear()
    rep2 = caption_pages(engine, blobs, ds, cap, "brief_v1", concurrency=2)
    assert rep2.cached == 4 and rep2.captioned == 4
    assert len(enrichment_rows(engine, ds)) == 8
    assert max(cap.completed.values()) == 1
    with engine.connect() as conn:
        ids = [
            r[0]
            for r in conn.execute(
                text(
                    "SELECT p.id FROM page p JOIN document d ON d.id = p.document_id"
                    " WHERE d.dataset_id = :d ORDER BY p.id LIMIT 2"
                ),
                {"d": ds},
            )
        ]
    sub = caption_pages(engine, blobs, ds, cap, "dense_v1", page_ids=ids)
    assert sub.total == 2 and sub.captioned == 2


class _Killed(BaseException):
    """Simulates the process dying (not an Exception, so workers don't swallow it)."""


class KillAfter(CountingCaptioner):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n, self.started = n, 0

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        with self.lock:
            self.started += 1
            if self.started > self.n:
                raise _Killed
        return super().caption(target, prompt)


def test_kill_and_resume_50_pages_exactly_once(engine: Engine, blobs: BlobStore) -> None:
    ds = ingest_images(engine, blobs, slug(), 50)
    killer = KillAfter(20)
    with pytest.raises(_Killed):
        caption_pages(engine, blobs, ds, killer, "dense_v1", concurrency=4)
    stored = len(enrichment_rows(engine, ds))
    assert 20 <= stored < 50
    assert sum(killer.completed.values()) == stored

    resumed = CountingCaptioner()
    rep = caption_pages(engine, blobs, ds, resumed, "dense_v1", concurrency=4)
    assert (rep.cached, rep.captioned) == (stored, 50 - stored)
    rows = enrichment_rows(engine, ds)
    assert len(rows) == 50 and len({r.target_id for r in rows}) == 50
    both = killer.completed + resumed.completed
    assert len(both) == 50 and set(both.values()) == {1}  # no page captioned twice


def test_kill_and_resume_real_sigkill_with_fake_muse_cli(
    migrated_db_url: str, engine: Engine, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    blobs = BlobStore(data / "blobs")
    s = slug()
    ds = ingest_images(engine, blobs, s, 50)
    bindir = tmp_path / "bin"
    exe = install_fake_muse(bindir, delay_s=0.25)
    env = {
        **os.environ,
        "MMRAG_DATABASE_URL": migrated_db_url,
        "MMRAG_DATA_DIR": str(data),
    }
    cmd = [
        sys.executable, "-c", "from mmrag.cli.main import app; app()",
        "caption", "run", "--dataset", s, "--captioner", "cli:muse", "--prompt", "dense_v1",
        "--concurrency", "4", "--param", f"executable={exe}",
        "--param", 'revision="fake-1"',
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 90
    while len(enrichment_rows(engine, ds)) < 12 and time.time() < deadline:
        time.sleep(0.1)
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    stored = len(enrichment_rows(engine, ds))
    assert 12 <= stored < 50, "job should be killed partway"

    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    rows = enrichment_rows(engine, ds)
    assert len(rows) == 50 and len({r.target_id for r in rows}) == 50
    calls = fake_muse_calls(bindir)
    per_image = Counter(c["sha"] for c in calls)
    assert len(per_image) == 50
    # only pages in flight at the kill may have been called twice
    assert sum(per_image.values()) - 50 <= 4


# --------------------------------------------------------------------------- quota pausing


class AllowanceCaptioner(CountingCaptioner):
    """Reports a scripted allowance after each call and records the fake clock at call start."""

    def __init__(self, clock: FakeClock, allowance_for: Any, call_s: float = 0.0) -> None:
        super().__init__()
        self.clock, self.allowance_for, self.starts = clock, allowance_for, []
        self.call_s = call_s

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        self.starts.append(self.clock.now_ms)
        time.sleep(self.call_s)
        res = super().caption(target, prompt)
        n = len(self.starts)
        return CaptionResult(
            res.text, 0.0, 1, 1, None, {"allowance": self.allowance_for(n, self.clock.now_ms)}
        )


def test_quota_pause_until_reset_then_resume(engine: Engine, blobs: BlobStore) -> None:
    ds = ingest_images(engine, blobs, slug(), 6)
    clock = FakeClock(5_000_000.0)
    reset_at = clock.now_ms + 3_600_000.0  # 1 hour

    def allowance(n: int, now_ms: float) -> dict[str, Any]:
        used = 93 if n == 3 else 40
        return {
            "window": {"used_percent": used, "resets_at_ms": reset_at},
            "weekly": {"used_percent": 4, "resets_at_ms": reset_at * 2},
        }

    cap = AllowanceCaptioner(clock, allowance)
    gate = QuotaGate(90, clock=clock, sleep=clock.sleep)
    rep = caption_pages(engine, blobs, ds, cap, "brief_v1", concurrency=1, gate=gate)
    assert rep.captioned == 6 and rep.pauses == 1
    assert cap.starts[:3] == [5_000_000.0] * 3
    assert all(t >= reset_at for t in cap.starts[3:])  # nothing ran during the pause
    assert clock.now_ms == reset_at and rep.paused_s == pytest.approx(3600.0)
    assert len(enrichment_rows(engine, ds)) == 6  # the paused page's caption was kept too


def test_quota_pause_with_concurrency_blocks_all_workers(engine: Engine, blobs: BlobStore) -> None:
    ds = ingest_images(engine, blobs, slug(), 12)
    clock = FakeClock(7_000_000.0)
    reset_at = clock.now_ms + 600_000.0

    started_at_trigger: list[int] = []

    def allowance(n: int, now_ms: float) -> dict[str, Any]:
        if n == 4:
            started_at_trigger.append(len(cap.starts))
        return {"weekly": {"used_percent": 95 if n == 4 else 10, "resets_at_ms": reset_at}}

    cap = AllowanceCaptioner(clock, allowance, call_s=0.05)
    gate = QuotaGate(90, clock=clock, sleep=clock.sleep)
    rep = caption_pages(engine, blobs, ds, cap, "brief_v1", concurrency=4, gate=gate)
    assert rep.captioned == 12 and gate.pauses == 1
    # after the trigger only calls already past the gate (<= concurrency - 1) may start early
    early = [t for t in cap.starts[started_at_trigger[0] :] if t < reset_at]
    assert len(early) <= 3
    assert any(t >= reset_at for t in cap.starts) or started_at_trigger[0] >= 12
    assert clock.now_ms == reset_at


# --------------------------------------------------------------------------- export / import


@pytest.fixture()
def fresh_engine(migrated_db_url: str) -> Iterator[Engine]:
    name = f"mmrag_test_{uuid.uuid4().hex[:10]}"
    url = make_url(migrated_db_url).set(database=name).render_as_string(hide_password=False)
    admin = _admin_engine(migrated_db_url)
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    db.upgrade(url)
    eng = db.make_engine(url)
    try:
        yield eng
    finally:
        eng.dispose()
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.mark.parametrize("layout", ["hf_dir", "parquet_file"])
def test_precomputed_round_trip_into_fresh_db(
    engine: Engine, fresh_engine: Engine, blobs: BlobStore, tmp_path: Path, layout: str
) -> None:
    s = slug()
    ds = ingest_images(engine, blobs, s, 20)
    exe = install_fake_muse(tmp_path / "bin")
    muse = MuseCaptioner(executable=str(exe), revision="fake-1")
    caption_pages(engine, blobs, ds, muse, "dense_v1", concurrency=4)
    h = caption_config_hash(muse, "dense_v1")
    out = tmp_path / ("set" if layout == "hf_dir" else "set.parquet")
    exp = export_captions(engine, ds, h, out, captioner=muse)
    assert exp.rows == 20
    if layout == "hf_dir":
        assert (out / "data" / "train-00000-of-00001.parquet").is_file()
        assert "config_hash" in (out / "README.md").read_text()
        assert (out / "caption_set.json").is_file()

    ds2 = ingest_images(fresh_engine, blobs, s, 20)
    imp = import_captions(fresh_engine, ds2, out)
    assert (imp.imported, imp.skipped_existing, imp.missing_pages) == (20, 0, 0)
    assert imp.config_hash == h

    def texts(eng: Engine, d: int) -> dict[str, str]:
        with eng.connect() as conn:
            return {
                r[0]: r[1]
                for r in conn.execute(
                    text(
                        "SELECT p.external_id, e.text FROM enrichment e JOIN page p"
                        " ON p.id = e.target_id JOIN document dd ON dd.id = p.document_id"
                        " WHERE dd.dataset_id = :d AND e.config_hash = :h"
                    ),
                    {"d": d, "h": h},
                )
            }

    assert texts(fresh_engine, ds2) == texts(engine, ds) and len(texts(engine, ds)) == 20
    assert import_captions(fresh_engine, ds2, out).imported == 0  # idempotent

    pre = PrecomputedCaptioner(out)
    assert caption_config_hash(pre, "dense_v1") == h
    calls_before = len(fake_muse_calls(tmp_path / "bin"))
    rep = caption_pages(fresh_engine, blobs, ds2, pre, "dense_v1")
    assert (rep.cached, rep.captioned, rep.failed) == (20, 0, 0)
    assert len(fake_muse_calls(tmp_path / "bin")) == calls_before  # zero captioner calls


def test_precomputed_captioner_fills_a_fresh_db_without_models(
    engine: Engine, fresh_engine: Engine, blobs: BlobStore, tmp_path: Path
) -> None:
    s = slug()
    ds = ingest_images(engine, blobs, s, 5)
    cap = CountingCaptioner()
    caption_pages(engine, blobs, ds, cap, "brief_v1")
    h = caption_config_hash(cap, "brief_v1")
    with pytest.raises(ValueError, match="no captions"):
        export_captions(engine, ds, "0" * 64, tmp_path / "none")
    export_captions(engine, ds, h, tmp_path / "set")
    ds2 = ingest_images(fresh_engine, blobs, s, 5)
    pre = PrecomputedCaptioner(tmp_path / "set")
    rep = caption_pages(fresh_engine, blobs, ds2, pre, "brief_v1", concurrency=2)
    assert rep.captioned == 5
    assert rep.config_hash == h
    sha = hashlib.sha256(b"x").hexdigest()
    assert sha and len(enrichment_rows(fresh_engine, ds2, h)) == 5


def test_cli_status_and_export_import_smoke(
    migrated_db_url: str, engine: Engine, tmp_path: Path
) -> None:
    data = tmp_path / "data"
    blobs = BlobStore(data / "blobs")
    s = slug()
    ingest_images(engine, blobs, s, 6)
    env = {**os.environ, "MMRAG_DATABASE_URL": migrated_db_url, "MMRAG_DATA_DIR": str(data)}

    def mmrag(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", "from mmrag.cli.main import app; app()", "caption", *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    r = mmrag("status", "--dataset", s, "--prompt", "brief_v1")
    assert r.returncode == 0 and "0/6" in r.stdout
    r = mmrag("run", "--dataset", s, "--captioner", "fake", "--prompt", "brief_v1", "--limit", "4")
    assert r.returncode == 0, r.stderr
    assert "captioned=4" in r.stdout
    r = mmrag("status", "--dataset", s, "--prompt", "brief_v1")
    assert "4/6" in r.stdout, r.stdout
    out = tmp_path / "exp"
    r = mmrag("export", "--dataset", s, "--prompt", "brief_v1", "--out", str(out))
    assert r.returncode == 0 and "exported 4" in r.stdout, r.stdout + r.stderr
    r = mmrag("import", "--dataset", s, "--path", str(out))
    assert "imported 0 (skipped existing 4" in r.stdout, r.stdout + r.stderr
    assert load_settings(None) is not None


def test_export_drop_metadata_omits_keys_and_keeps_hash(
    engine: Engine, blobs: BlobStore, tmp_path: Path
) -> None:
    from mmrag.enrich.precomputed import read_caption_set

    s = slug()
    ds = ingest_images(engine, blobs, s, 3)
    exe = install_fake_muse(tmp_path / "bin")
    muse = MuseCaptioner(executable=str(exe), revision="fake-1")
    caption_pages(engine, blobs, ds, muse, "dense_v1")
    h = caption_config_hash(muse, "dense_v1")
    kept = export_captions(engine, ds, h, tmp_path / "all")
    dropped = export_captions(engine, ds, h, tmp_path / "pub", drop_metadata=("allowance",))
    assert kept.config_hash == dropped.config_hash == h
    _, all_rows = read_caption_set(tmp_path / "all")
    meta, pub_rows = read_caption_set(tmp_path / "pub")
    assert meta["config_hash"] == h
    assert all("allowance" in json.loads(r["metadata_json"]) for r in all_rows)
    assert not any("allowance" in json.loads(r["metadata_json"]) for r in pub_rows)
    assert [r["caption"] for r in pub_rows] == [r["caption"] for r in all_rows]
