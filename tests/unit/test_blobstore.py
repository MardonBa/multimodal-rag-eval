import os
from pathlib import Path

import pytest

from mmrag.core.blobstore import BlobNotFoundError, BlobStore
from mmrag.core.hashing import sha256_hex


def test_same_bytes_same_path(tmp_path: Path) -> None:
    store = BlobStore(tmp_path)
    h1 = store.put_bytes(b"page image")
    h2 = store.put_bytes(b"page image")
    assert h1 == h2 == sha256_hex(b"page image")
    assert store.path_for(h1) == tmp_path / h1[:2] / h1[2:4] / h1
    assert store.get_bytes(h1) == b"page image"
    assert store.put_bytes(b"other") != h1


def test_put_file(tmp_path: Path) -> None:
    src = tmp_path / "x.bin"
    src.write_bytes(b"abc")
    store = BlobStore(tmp_path / "blobs")
    assert store.get_bytes(store.put_file(src)) == b"abc"


def test_crash_leaves_no_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = BlobStore(tmp_path)
    data = b"x" * 10_000

    def boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated crash during rename")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="simulated crash"):
        store.put_bytes(data)
    digest = sha256_hex(data)
    assert not store.exists(digest)
    assert list((tmp_path / ".tmp").iterdir()) == []

    monkeypatch.undo()
    assert store.get_bytes(store.put_bytes(data)) == data


def test_rejects_bad_digest_and_missing(tmp_path: Path) -> None:
    store = BlobStore(tmp_path)
    with pytest.raises(ValueError):
        store.path_for("../../etc/passwd")
    with pytest.raises(BlobNotFoundError):
        store.get_bytes("0" * 64)
    assert store.is_writable()
