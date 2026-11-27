"""Check that EmbeddingGemma 2 on this machine matches the vectors already in the DB.

Re-embeds a sample of chunks from existing (Mac/MPS-built) embedding sets and reports the
cosine similarity to the stored vectors. Run it on the GPU pod before starting the Phase 1
queue: new runs mix cached MPS document vectors with query vectors embedded here, so the two
devices must agree.

    uv run python scripts/gpu_parity.py            # finance_en image + text d768, 16 chunks
    uv run python scripts/gpu_parity.py --n 32 --min-cos 0.999

Exits 1 if the device isn't CUDA (unless --allow-cpu) or any cosine is below --min-cos.
Writes nothing to the DB.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from sqlalchemy import create_engine, text

from mmrag.core.blobstore import BlobStore
from mmrag.core.settings import load_settings
from mmrag.embed import get_embedder
from mmrag.embed.inputs import chunk_inputs

# finance_en page_image embedding sets built on the M3 (config_hash prefixes).
DEFAULT_SETS = ["a604c8b4dc", "a4b65adc14"]  # image d768, text d768


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sets", nargs="+", default=DEFAULT_SETS, help="embedding_set hash prefixes")
    ap.add_argument("--n", type=int, default=16, help="chunks sampled per set")
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--seed", type=float, default=0.42, help="setseed() value for sampling")
    args = ap.parse_args()

    settings = load_settings()
    engine = create_engine(settings.database_url)
    blobs = BlobStore(settings.blob_dir)
    embedder = get_embedder("embeddinggemma-2", batch_size=4, dtype="float32")
    device = getattr(embedder, "device", "?")
    print(f"device={device} dtype={getattr(embedder, 'dtype', '?')}")
    if device != "cuda" and not args.allow_cpu:
        print("error: torch does not see a CUDA GPU (check the driver supports CUDA 13)")
        return 1

    worst = 1.0
    for prefix in args.sets:
        with engine.begin() as conn:
            es = conn.execute(
                text(
                    "SELECT id, input_mode, dim, status FROM embedding_set "
                    "WHERE config_hash LIKE :p"
                ),
                {"p": prefix + "%"},
            ).one()
            if es.status != "complete":
                print(f"error: embedding_set {prefix} is {es.status}")
                return 1
            conn.execute(text("SELECT setseed(:s)"), {"s": args.seed})
            rows = conn.execute(
                text(
                    "SELECT chunk_id, vector::text AS v FROM embedding "
                    "WHERE embedding_set_id = :es ORDER BY random() LIMIT :n"
                ),
                {"es": es.id, "n": args.n},
            ).all()
        ids = [int(r.chunk_id) for r in rows]
        stored = np.array([json.loads(r.v) for r in rows], dtype=np.float64)
        fresh = np.zeros_like(stored)
        for start in range(0, len(ids), 4):
            items = chunk_inputs(engine, blobs, ids[start : start + 4], es.input_mode)
            fresh[start : start + 4] = embedder.embed_corpus(items, es.input_mode)
        cos = np.sum(stored * fresh, axis=1) / (
            np.linalg.norm(stored, axis=1) * np.linalg.norm(fresh, axis=1)
        )
        worst = min(worst, float(cos.min()))
        print(
            f"{prefix} {es.input_mode:>7} d{es.dim}: n={len(ids)} "
            f"cos min={cos.min():.6f} mean={cos.mean():.6f}"
        )

    embedder.close()
    ok = worst >= args.min_cos
    print(("PASS" if ok else "FAIL") + f": worst cosine {worst:.6f} (threshold {args.min_cos})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
