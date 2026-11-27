"""System One question plumbing shared by the d1 (local, llama.cpp) and Jev rerankers."""

from __future__ import annotations

import base64
import io
from collections.abc import Mapping
from typing import Any

from PIL import Image

from mmrag.interfaces.types import InputMode, QueryInput, RerankCandidate
from mmrag.rerank import templates
from mmrag.rerank.base import IMAGE_MODES, RerankError, to_pil


def state_for(
    query: QueryInput, candidate: RerankCandidate, input_mode: InputMode
) -> dict[str, str]:
    """The `state` JSON for one candidate (DESIGN.md input-mode table)."""
    return templates.build_state(query.text, candidate.text, input_mode != "image")


def image_for(candidate: RerankCandidate, input_mode: InputMode) -> Image.Image | None:
    if input_mode not in IMAGE_MODES:
        return None
    assert candidate.image is not None  # checked by RerankerBase._prepare
    return to_pil(candidate.image)


def data_uri(data: bytes) -> str:
    """JPEG data URI of an encoded image (the llama.cpp `images` format)."""
    buf = io.BytesIO()
    to_pil(data).save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _answers(payload: Any) -> Mapping[str, Any] | None:
    """Find the `answers` mapping at the top level or under a `result`/`data`/`output` wrapper."""
    if not isinstance(payload, Mapping):
        return None
    if isinstance(payload.get("answers"), Mapping):
        return payload["answers"]  # pyright: ignore[reportUnknownVariableType]
    for wrapper in ("result", "data", "output", "response"):
        inner = payload.get(wrapper)
        found = _answers(inner)
        if found is not None:
            return found
    return None


def parse_answer(payload: Any, name: str = templates.QUESTION_NAME) -> Mapping[str, Any]:
    """The named question's answer from a (tolerantly parsed) System One response.

    Accepts `{"answers": {name: {"noul": p, ...}}}`, the same under a `result`/`data` wrapper,
    and a bare number as the answer (treated as a noul probability).
    """
    answers = _answers(payload)
    if answers is None:
        raise RerankError(f"response has no 'answers': {str(payload)[:200]}")
    if name not in answers:
        raise RerankError(f"response has no answer {name!r}: {sorted(answers)}")
    answer = answers[name]
    if isinstance(answer, bool):
        raise RerankError(f"unusable answer {answer!r}")
    if isinstance(answer, int | float):
        return {"type": "noul", "noul": float(answer)}
    if isinstance(answer, Mapping):
        return answer  # pyright: ignore[reportUnknownVariableType]
    raise RerankError(f"unusable answer {answer!r}")


def score_from_payload(payload: Any, prompt_version: str) -> float:
    answer = parse_answer(payload)
    try:
        return templates.answer_score(answer, prompt_version)
    except (KeyError, TypeError, ValueError) as exc:
        raise RerankError(f"answer lacks a usable score for {prompt_version}: {answer}") from exc
