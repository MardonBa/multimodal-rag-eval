"""Datasets: contract v1, validator, adapters (`contract`, `beir`, `vidore_v3`), and ingest."""

from mmrag.datasets.adapters import ADAPTERS, get_adapter
from mmrag.datasets.ingest import IngestReport, IngestValidationError, ingest_dataset
from mmrag.datasets.model import ContractStream, DatasetLoadError
from mmrag.datasets.store import dataset_id_for, list_datasets, load_documents, query_set_id_for
from mmrag.datasets.validate import ValidationReport, validate_stream, validate_tables

__all__ = [
    "ADAPTERS",
    "ContractStream",
    "DatasetLoadError",
    "IngestReport",
    "IngestValidationError",
    "ValidationReport",
    "dataset_id_for",
    "get_adapter",
    "ingest_dataset",
    "list_datasets",
    "load_documents",
    "query_set_id_for",
    "validate_stream",
    "validate_tables",
]
