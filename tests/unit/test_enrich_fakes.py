"""Shared helpers for the WS-D tests: a fake `muse` executable, JSONL events, tiny images.

The fake CLI is driven by a JSON config file next to the script (so tests can change its
behavior between calls) and appends one JSON line per call to a call log.
"""

from __future__ import annotations

import hashlib
import io
import json
import stat
import sys
from pathlib import Path
from typing import Any

from PIL import Image

FAKE_MUSE = """#!{python}
import hashlib, json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
cfg_path = os.path.join(here, "fake_muse.json")
cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {{}}
if "--version" in sys.argv:
    print(cfg.get("version", "Muse Code 9.9.9 (9.9.9-Rtest.1)"))
    sys.exit(0)
args = sys.argv[1:]
image = args[args.index("--image") + 1]
sha = hashlib.sha256(open(image, "rb").read()).hexdigest()
with open(os.path.join(here, "calls.jsonl"), "a") as fh:
    fh.write(json.dumps({{"sha": sha, "cwd": os.getcwd(), "cwd_entries": os.listdir("."),
                          "argv": args, "t": time.time()}}) + "\\n")
time.sleep(cfg.get("delay_s", 0))
n = sum(1 for _ in open(os.path.join(here, "calls.jsonl")))
if cfg.get("fail_calls") and n in cfg["fail_calls"]:
    print("muse: boom", file=sys.stderr)
    sys.exit(3)
if cfg.get("no_event_calls") and n in cfg["no_event_calls"]:
    print(json.dumps({{"payload_type": "run.usage", "payload": {{}}}}))
    sys.exit(0)
events = [
    {{"payload_type": "session.run.linked", "payload": {{}}}},
    {{"payload_type": "run.terminal.completed",
      "payload": {{"text": json.dumps({{"caption": "caption " + sha[:12]}})}}}},
    {{"payload_type": "run.usage", "payload": {{
        "models": [{{"model": "muse-spark-1.3", "input_tokens": 21000, "output_tokens": 300,
                    "reasoning_tokens": 100, "cached_tokens": 0}}],
        "allowance": cfg.get("allowance", {{
            "window": {{"used_percent": 1, "resets_at_ms": 1}},
            "weekly": {{"used_percent": 4, "resets_at_ms": 2}}}})}}}},
]
print("noise line that is not json")
for e in events:
    print(json.dumps(e))
"""


def install_fake_muse(directory: Path, **config: Any) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "muse"
    script.write_text(FAKE_MUSE.format(python=sys.executable))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    set_fake_muse_config(directory, **config)
    return script


def set_fake_muse_config(directory: Path, **config: Any) -> None:
    (directory / "fake_muse.json").write_text(json.dumps(config))


def fake_muse_calls(directory: Path) -> list[dict[str, Any]]:
    log = directory / "calls.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line]


def make_image(i: int, size: tuple[int, int] = (64, 48), fmt: str = "PNG") -> bytes:
    """A small, distinct-per-`i` image."""
    seed = hashlib.sha256(str(i).encode()).digest()
    im = Image.new("RGB", size, (seed[0], seed[1], seed[2]))
    for k in range(8):
        im.putpixel((k, i % size[1]), (seed[3 + k], 0, 255))
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def muse_events(
    caption: str | None = "a caption",
    *,
    models: list[dict[str, Any]] | None = None,
    allowance: dict[str, Any] | None = None,
) -> str:
    """JSONL stdout like the real CLI's (plus a stray non-JSON line)."""
    events: list[dict[str, Any]] = [{"payload_type": "runtime.command.accepted", "payload": {}}]
    if caption is not None:
        events.append(
            {
                "payload_type": "run.terminal.completed",
                "payload": {"terminal": "completed", "text": json.dumps({"caption": caption})},
            }
        )
    payload: dict[str, Any] = {
        "models": models
        if models is not None
        else [
            {
                "model": "muse-spark-1.3",
                "input_tokens": 21103,
                "cached_tokens": 0,
                "output_tokens": 238,
                "reasoning_tokens": 143,
            }
        ]
    }
    if allowance is not None:
        payload["allowance"] = allowance
    events.append({"payload_type": "run.usage", "payload": payload})
    return "muse: info line\n" + "\n".join(json.dumps(e) for e in events) + "\n"


def ingest_images(engine: Any, blobs: Any, slug: str, n: int, *, version: str = "1") -> int:
    """Insert a dataset with `n` single-page documents with distinct images; returns dataset_id."""
    from sqlalchemy import insert, text

    from mmrag.db import schema as s

    with engine.begin() as conn:
        ds = int(
            conn.execute(
                insert(s.dataset)
                .values(slug=slug, name=slug, version=version, loader="test", loader_version="1")
                .returning(text("id"))
            ).scalar_one()
        )
        for i in range(n):
            doc = int(
                conn.execute(
                    insert(s.document)
                    .values(dataset_id=ds, external_id=f"doc{i:03d}")
                    .returning(text("id"))
                ).scalar_one()
            )
            conn.execute(
                insert(s.page).values(
                    document_id=doc,
                    page_no=1,
                    external_id=f"{slug}-p{i:03d}",
                    image_blob_hash=blobs.put_bytes(make_image(i, fmt="PNG")),
                    canonical_text=f"ocr text {i}",
                    text_source="ocr",
                )
            )
    return ds
