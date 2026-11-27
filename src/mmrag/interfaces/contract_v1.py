"""Dataset contract v1 check.

`minimal_validate` keeps its original public name but delegates to the full validator in
`mmrag.datasets.validate` (errors only, no image decoding). Use `mmrag.datasets.validate`
directly for warnings, the summary card, and image decoding.
"""

from __future__ import annotations

from dataclasses import dataclass

from mmrag.interfaces.types import ContractTables

CONTRACT_VERSION = 1


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    severity: str = "error"  # "error" | "warning"


def minimal_validate(tables: ContractTables) -> list[Issue]:
    from mmrag.datasets.validate import validate_tables

    return validate_tables(tables, decode_images=False).errors
