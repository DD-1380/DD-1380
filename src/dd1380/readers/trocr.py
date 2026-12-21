"""TrOCR reader for one split of text fields.

The model is loaded on the reader instance, not from the environment. It
reads the crops it is given and does not see the rest of the page. Weights
are not bundled; pass the model id or a local directory.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Sequence

from dd1380.readers.text import TextField, TextGuess, TextManifest

_EDGE_JUNK = " .,:;'\"()[]"


class TrocrTextModel:
    def __init__(
        self,
        model_name: str,
        *,
        revision: str = "main",
        beams: int = 4,
        max_tokens: int = 48,
        batch_size: int = 1,
    ) -> None:
        if beams < 1 or max_tokens < 1 or batch_size < 1:
            raise ValueError("beams, max_tokens, and batch_size must be positive.")
        self.manifest = TextManifest(
            id=model_name,
            version=revision,
            family="trocr",
            reports_confidence=True,
            inset=0.03,
        )
        self._beams = beams
        self._max_tokens = max_tokens
        self._batch_size = batch_size
        self._lock = threading.Lock()
        self._loaded: tuple | None = None

    def prepare(self) -> None:
        """Load the weights. The text stage calls this before its time budget starts."""

        with self._lock:
            self._load()

    def read_fields(self, fields: Sequence[TextField]) -> list[TextGuess]:
        import torch

        self.prepare()
        processor, model, device, dtype = self._loaded
        guesses: list[TextGuess | None] = [None] * len(fields)
        usable = [
            (index, field.image)
            for index, field in enumerate(fields)
            if field.image.size and min(field.image.shape[:2]) >= 4
        ]
        for start in range(0, len(usable), self._batch_size):
            chunk = usable[start : start + self._batch_size]
            with self._lock, torch.inference_mode():
                pixels = processor(images=[image for _, image in chunk], return_tensors="pt").pixel_values.to(device=device, dtype=dtype)
                # A repeated n-gram is blocked once. A line that never repeats
                # is decoded the same way.
                out = model.generate(
                    pixels,
                    num_beams=self._beams,
                    max_new_tokens=self._max_tokens,
                    no_repeat_ngram_size=3,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                scores = _confidences(out, model.generation_config.eos_token_id, self._beams)
            texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
            for (index, _), text, score in zip(chunk, texts, scores, strict=True):
                guesses[index] = TextGuess(text=text.strip(_EDGE_JUNK), score=float(score))
        return [guess if guess is not None else TextGuess(text="", score=0.0) for guess in guesses]

    def _load(self) -> None:
        if self._loaded is not None:
            return
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32
        source = self.manifest.id
        kwargs = {} if Path(source).is_dir() else {"revision": self.manifest.version}
        processor = TrOCRProcessor.from_pretrained(source, **kwargs)
        model = VisionEncoderDecoderModel.from_pretrained(source, **kwargs)
        self._loaded = (processor, model.to(device=device, dtype=dtype).eval(), device, dtype)


def _confidences(out, eos_token_id: int, beams: int) -> list[float]:
    import torch

    if beams > 1:
        return torch.exp(out.sequences_scores).tolist()
    tokens = out.sequences[:, 1:]
    probs = torch.stack(out.scores, 1).softmax(-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    is_eos = tokens == eos_token_id
    probs[(is_eos.cumsum(1) - is_eos.int()) > 0] = 1.0
    return probs.min(1).values.tolist()
