"""`local:transformers`: an in-process Hugging Face vision-language model (free, local).

The model loads lazily on first call and is pinned by `revision` (an HF commit SHA).
"""

from __future__ import annotations

import io
import threading
import time
from collections.abc import Mapping
from typing import Any

from PIL import Image

from mmrag.enrich.base import CaptionerBase, strip_caption_json
from mmrag.interfaces.types import CaptionResult, CaptionTarget


class TransformersCaptioner(CaptionerBase):
    kind = "local:transformers"
    provider = "huggingface"
    execution = "local"

    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        max_new_tokens: int = 512,
        device: str | None = None,
        max_image_side: int | None = None,
    ) -> None:
        self.model = model
        self._revision = revision
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.max_image_side = max_image_side
        self._loaded: tuple[Any, Any, Any] | None = None
        self._lock = threading.Lock()

    def _extra_params(self) -> Mapping[str, Any]:
        return {"max_new_tokens": self.max_new_tokens, "max_image_side": self.max_image_side}

    def _load(self) -> tuple[Any, Any, Any]:
        with self._lock:
            if self._loaded is None:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor

                device = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
                processor = AutoProcessor.from_pretrained(self.model, revision=self._revision)
                model = AutoModelForImageTextToText.from_pretrained(
                    self.model, revision=self._revision, dtype=torch.bfloat16
                ).to(device)  # pyright: ignore[reportArgumentType]
                model.eval()
                self._loaded = (processor, model, device)
            return self._loaded

    def unload(self) -> None:
        with self._lock:
            self._loaded = None

    def caption(self, target: CaptionTarget, prompt: str) -> CaptionResult:
        import torch

        processor, model, device = self._load()
        image = Image.open(io.BytesIO(target.image)).convert("RGB")
        if self.max_image_side:
            image.thumbnail((self.max_image_side, self.max_image_side))
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
            }
        ]
        started = time.perf_counter()
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        n_in = int(inputs["input_ids"].shape[-1])
        with torch.inference_mode(), self._lock:
            out = model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = out[0][n_in:]
        raw = processor.decode(new_tokens, skip_special_tokens=True)
        return CaptionResult(
            text=strip_caption_json(raw),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            input_tokens=n_in,
            output_tokens=int(new_tokens.shape[-1]),
            cost_usd=0.0,
            metadata={"model": self.model, "device": str(device)},
        )
