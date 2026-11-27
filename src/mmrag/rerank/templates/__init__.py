"""Versioned relevance question templates for decision rerankers (DESIGN.md §3, `relevance_v1`).

A template is a `{name: question}` mapping in the System One question schema. Changing a
template's text requires a new version key; the version is part of the reranker's params and
therefore of its `config_hash`.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

RELEVANCE_V1 = "relevance_v1"
RELEVANCE_GRADED_V1 = "relevance_graded_v1"

QUESTION_NAME = "relevant"

_TEMPLATES: dict[str, dict[str, Any]] = {
    RELEVANCE_V1: {
        QUESTION_NAME: {
            "type": "noul",
            "instructions": (
                "Does this document contain information that answers or directly helps "
                "answer the query?"
            ),
            "criteria": {
                "true": "The document contains facts, data, tables, or figures needed to "
                "answer the query.",
                "false": "The document is off-topic, or only mentions related terms without "
                "helping answer the query.",
            },
        }
    },
    RELEVANCE_GRADED_V1: {
        QUESTION_NAME: {
            "type": "score",
            "instructions": (
                "How well does this document answer the query? Judge only from the document."
            ),
            "criteria": [
                "Irrelevant: off-topic for the query.",
                "Related, but does not answer the query.",
                "Partially answers the query.",
                "Fully answers the query.",
            ],
        }
    },
}

PROMPT_VERSIONS: tuple[str, ...] = tuple(_TEMPLATES)


def questions(prompt_version: str) -> dict[str, Any]:
    """A fresh copy of the template's questions (callers may not mutate the registry)."""
    try:
        return copy.deepcopy(_TEMPLATES[prompt_version])
    except KeyError:
        raise ValueError(
            f"unknown prompt_version {prompt_version!r}; known: {list(PROMPT_VERSIONS)}"
        ) from None


def is_graded(prompt_version: str) -> bool:
    return prompt_version == RELEVANCE_GRADED_V1


def n_levels(prompt_version: str) -> int:
    """Number of ordered levels of a graded template (2 for the yes/no template)."""
    q = _TEMPLATES[prompt_version][QUESTION_NAME]
    criteria = q["criteria"]
    return len(criteria) if isinstance(criteria, list) else 2  # pyright: ignore[reportUnknownArgumentType]


def build_state(
    query_text: str | None, document_text: str | None, include_document: bool
) -> dict[str, str]:
    """The `state` JSON: `{"query": q}` plus `"document"` when the text is part of the input."""
    state: dict[str, str] = {"query": query_text or ""}
    if include_document:
        state["document"] = document_text or ""
    return state


def answer_score(answer: Mapping[str, Any], prompt_version: str) -> float:
    """Relevance score in [0, 1] from one answer.

    `relevance_v1`: the noul answer's P(yes). Graded: the expected level over the level
    probabilities (mean readout), normalised by the top level so scores stay in [0, 1].
    """
    if is_graded(prompt_version):
        probs = answer.get("probabilities")
        top = n_levels(prompt_version) - 1
        if isinstance(probs, Mapping) and probs:
            expected = sum(int(k) * float(v) for k, v in probs.items())  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
        else:
            expected = float(answer["score"])
        return min(1.0, max(0.0, expected / top))
    value = answer["noul"]
    return min(1.0, max(0.0, float(value)))
