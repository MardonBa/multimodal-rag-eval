"""Run bundles (DESIGN.md §13): export, validation and the results report (M2).

`export_bundle` writes a portable bundle from the database, `validate_bundle` checks one (schema,
file hashes, config hashes, exact metric recompute against gold), and `mmrag.export.report`
renders the Markdown results report from the database or from a bundle.
"""

from mmrag.export.collect import BundleTables, ExportError, collect_tables, select_run_ids
from mmrag.export.reader import Bundle, BundleError, open_bundle
from mmrag.export.schema import BUNDLE_VERSION, PARQUET_FILES
from mmrag.export.validate import Problem, ValidationReport, validate_bundle
from mmrag.export.writer import ExportReport, export_bundle

__all__ = [
    "BUNDLE_VERSION",
    "PARQUET_FILES",
    "Bundle",
    "BundleError",
    "BundleTables",
    "ExportError",
    "ExportReport",
    "Problem",
    "ValidationReport",
    "collect_tables",
    "export_bundle",
    "open_bundle",
    "select_run_ids",
    "validate_bundle",
]
