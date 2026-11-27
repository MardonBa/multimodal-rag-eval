"""Captioning (WS-D): pluggable captioners, versioned prompts, resumable quota-aware runs."""

from mmrag.enrich.base import (
    CaptionError,
    MissingApiKeyError,
    RetryableCaptionError,
    caption_config_hash,
)
from mmrag.enrich.factory import KINDS, get_captioner
from mmrag.enrich.pipeline import CaptionReport, QuotaGate, caption_pages
from mmrag.enrich.precomputed import (
    ExportReport,
    ImportReport,
    export_captions,
    import_captions,
)
from mmrag.enrich.prompts import available_prompts, load_prompt

__all__ = [
    "KINDS",
    "CaptionError",
    "CaptionReport",
    "ExportReport",
    "ImportReport",
    "MissingApiKeyError",
    "QuotaGate",
    "RetryableCaptionError",
    "available_prompts",
    "caption_config_hash",
    "caption_pages",
    "export_captions",
    "get_captioner",
    "import_captions",
    "load_prompt",
]
