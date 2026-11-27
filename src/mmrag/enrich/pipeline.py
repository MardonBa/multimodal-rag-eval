"""Caption a dataset's pages: worker pool, resumable via the `enrichment` unique key,
with quota-aware pausing (DESIGN.md section 3.3)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Connection, Engine, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from mmrag.core.blobstore import BlobStore
from mmrag.db import schema as s
from mmrag.enrich.base import CaptionerBase, caption_config_hash
from mmrag.enrich.prompts import load_prompt
from mmrag.interfaces.protocols import Captioner
from mmrag.interfaces.types import CaptionResult, CaptionTarget

log = logging.getLogger("mmrag.enrich")

DEFAULT_PAUSE_THRESHOLD = 90.0
FALLBACK_PAUSE_S = 300.0


def _wall_ms() -> float:
    return time.time() * 1000.0


class QuotaGate:
    """Pauses every worker once an allowance meter reaches `pause_threshold` percent.

    `observe` is fed each result's `metadata["allowance"]` (`window` / `weekly` with
    `used_percent` and `resets_at_ms`). Workers call `wait` before each call; the gate blocks
    until the latest reset time of the exhausted meters, then lets them resume. `clock` (ms)
    and `sleep` (seconds) are injectable so tests can use a fake clock.
    """

    def __init__(
        self,
        pause_threshold: float = DEFAULT_PAUSE_THRESHOLD,
        *,
        clock: Callable[[], float] = _wall_ms,
        sleep: Callable[[float], None] = time.sleep,
        max_sleep_s: float = 30.0,
    ) -> None:
        self.pause_threshold = pause_threshold
        self._clock = clock
        self._sleep = sleep
        self._max_sleep_s = max_sleep_s
        self._lock = threading.Lock()
        self._resume_at_ms: float | None = None
        self._paused_at_ms = 0.0
        self.paused_s = 0.0
        self.pauses = 0
        self.last_allowance: Mapping[str, Any] | None = None

    def observe(self, allowance: Mapping[str, Any] | None) -> None:
        if not allowance:
            return
        resume = 0.0
        over = False
        for meter in allowance.values():
            if not isinstance(meter, Mapping):
                continue
            used = meter.get("used_percent")  # pyright: ignore[reportUnknownMemberType]
            if used is None or float(used) < self.pause_threshold:  # pyright: ignore[reportUnknownArgumentType]
                continue
            resets = meter.get("resets_at_ms")  # pyright: ignore[reportUnknownMemberType]
            now = self._clock()
            when = float(resets) if resets is not None else now + FALLBACK_PAUSE_S * 1000  # pyright: ignore[reportUnknownArgumentType]
            if when > now:
                over = True
                resume = max(resume, when)
        with self._lock:
            self.last_allowance = allowance
            if over and (self._resume_at_ms is None or resume > self._resume_at_ms):
                if self._resume_at_ms is None:
                    self.pauses += 1
                    self._paused_at_ms = self._clock()
                    log.warning(
                        "allowance >= %.0f%%: pausing until %.0f ms epoch",
                        self.pause_threshold,
                        resume,
                    )
                self._resume_at_ms = resume

    def wait(self) -> None:
        while True:
            with self._lock:
                resume = self._resume_at_ms
                now = self._clock()
                if resume is None or now >= resume:
                    if resume is not None:
                        log.info("allowance reset reached: resuming")
                        self.paused_s += (now - self._paused_at_ms) / 1000.0
                    self._resume_at_ms = None
                    return
            self._sleep(min((resume - now) / 1000.0, self._max_sleep_s))


@dataclass
class CaptionReport:
    dataset_id: int
    config_hash: str
    prompt_version: str
    total: int = 0  # pages with an image in the dataset (or `page_ids` selection)
    cached: int = 0  # already had a caption for this config before the call
    captioned: int = 0
    failed: int = 0
    paused_s: float = 0.0
    pauses: int = 0
    elapsed_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    failures: dict[int, str] = field(default_factory=dict)  # page_id -> error

    @property
    def remaining(self) -> int:
        return self.total - self.cached - self.captioned


@dataclass(frozen=True)
class _PendingPage:
    page_id: int
    external_id: str
    image_blob_hash: str


def _selection(dataset_id: int, page_ids: Sequence[int] | None) -> tuple[str, dict[str, Any]]:
    where = "d.dataset_id = :ds AND p.image_blob_hash IS NOT NULL"
    params: dict[str, Any] = {"ds": dataset_id}
    if page_ids is not None:
        where += " AND p.id = ANY(:pids)"
        params["pids"] = list(page_ids)
    return where, params


def _pending(
    conn: Connection,
    dataset_id: int,
    config_hash: str,
    page_ids: Sequence[int] | None,
) -> tuple[int, list[_PendingPage]]:
    where, params = _selection(dataset_id, page_ids)
    base = "FROM page p JOIN document d ON d.id = p.document_id WHERE " + where
    total = int(conn.execute(text("SELECT count(*) " + base), params).scalar_one())
    rows = conn.execute(
        text(
            "SELECT p.id, p.external_id, p.image_blob_hash "
            + base
            + " AND NOT EXISTS (SELECT 1 FROM enrichment e WHERE e.target_type = 'page'"
            " AND e.target_id = p.id AND e.config_hash = :h)"
            " ORDER BY d.id, p.page_no, p.id"
        ),
        {**params, "h": config_hash},
    ).all()
    return total, [_PendingPage(int(r[0]), str(r[1]), str(r[2])) for r in rows]


def _ensure_model(engine: Engine, captioner: Captioner) -> int | None:
    if not isinstance(captioner, CaptionerBase):
        return None
    spec = captioner.register()
    row = spec.to_row()
    with engine.begin() as conn:
        conn.execute(
            pg_insert(s.model).values(**row).on_conflict_do_nothing(index_elements=["slug"])
        )
        return int(
            conn.execute(select(s.model.c.id).where(s.model.c.slug == spec.slug)).scalar_one()
        )


def _store(
    engine: Engine,
    page: _PendingPage,
    res: CaptionResult,
    *,
    config_hash: str,
    prompt_version: str,
    model_id: int | None,
    meta: Mapping[str, Any],
) -> None:
    values = {
        "target_type": "page",
        "target_id": page.page_id,
        "kind": "caption",
        "model_id": model_id,
        "prompt_version": prompt_version,
        "config_hash": config_hash,
        "text": res.text,
        "latency_ms": res.latency_ms,
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "cost_usd": res.cost_usd,
        "metadata": {**dict(res.metadata), **meta},
    }
    with engine.begin() as conn:
        conn.execute(
            pg_insert(s.enrichment)
            .values(**values)
            .on_conflict_do_nothing(index_elements=["target_type", "target_id", "config_hash"])
        )


def caption_pages(
    engine: Engine,
    blobs: BlobStore,
    dataset_id: int,
    captioner: Captioner,
    prompt_version: str,
    *,
    concurrency: int = 4,
    limit: int | None = None,
    page_ids: Sequence[int] | None = None,
    pause_threshold: float = DEFAULT_PAUSE_THRESHOLD,
    gate: QuotaGate | None = None,
    progress: Callable[[CaptionReport], None] | None = None,
) -> CaptionReport:
    """Caption the pages of `dataset_id` that lack a caption for this captioner + prompt.

    Every caption is committed as soon as it returns, so a killed job loses at most the
    in-flight calls; re-running skips every (page, config_hash) already in `enrichment`.
    `limit` caps the number of *new* captions attempted in this call. A page whose captioner
    raises (after the captioner's own bounded retries) is recorded in `report.failures` and
    left uncaptioned, to be picked up by the next run.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    prompt = load_prompt(prompt_version)
    config_hash = caption_config_hash(captioner, prompt_version)
    gate = gate or QuotaGate(pause_threshold)
    report = CaptionReport(dataset_id, config_hash, prompt_version)
    with engine.connect() as conn:
        total, pending = _pending(conn, dataset_id, config_hash, page_ids)
    report.total = total
    report.cached = total - len(pending)
    if limit is not None:
        pending = pending[: max(limit, 0)]
    if not pending:
        return report
    model_id = _ensure_model(engine, captioner)
    queue = iter(pending)
    lock = threading.Lock()
    stop = threading.Event()
    started = time.perf_counter()

    def next_page() -> _PendingPage | None:
        with lock:
            return next(queue, None)

    def worker() -> None:
        while not stop.is_set():
            page = next_page()
            if page is None:
                return
            gate.wait()
            try:
                image = blobs.get_bytes(page.image_blob_hash)
                res = captioner.caption(CaptionTarget("page", page.external_id, image), prompt.text)
            except Exception as exc:
                log.warning("page %s failed: %s", page.page_id, exc)
                with lock:
                    report.failed += 1
                    report.failures[page.page_id] = f"{type(exc).__name__}: {exc}"
                continue
            allowance = res.metadata.get("allowance")
            gate.observe(allowance if isinstance(allowance, Mapping) else None)  # pyright: ignore[reportUnknownArgumentType]
            meta = {"prompt_text_sha256": prompt.sha256}
            _store(
                engine,
                page,
                res,
                config_hash=config_hash,
                prompt_version=prompt_version,
                model_id=model_id,
                meta=meta,
            )
            with lock:
                report.captioned += 1
                report.input_tokens += res.input_tokens or 0
                report.output_tokens += res.output_tokens or 0
                report.cost_usd += res.cost_usd or 0.0
            if progress is not None:
                progress(report)

    try:
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="caption") as pool:
            futures = [pool.submit(worker) for _ in range(concurrency)]
            try:
                for f in futures:
                    f.result()
            except BaseException:
                stop.set()
                raise
    finally:
        report.elapsed_s = time.perf_counter() - started
        report.paused_s = gate.paused_s
        report.pauses = gate.pauses
    return report
