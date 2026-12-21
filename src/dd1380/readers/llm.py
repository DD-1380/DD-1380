"""LLM reader for one split of text fields.

Each field is its own request. The label is a hint for the format of that
crop; the model is told not to invent text that is not visible. The client
is held on this instance. Nothing is read from the environment, and this
family does not report a calibrated confidence.
"""

from __future__ import annotations

import base64
from typing import Sequence

from dd1380.readers.text import TextField, TextGuess, TextManifest

_PROMPT = (
    "You are an OCR engine. Read the text in this image crop of a scanned "
    "form field and return ONLY the exact text you see, with no extra "
    "words, quotes, markdown, or commentary. If the crop is blank or has "
    "no legible text, return an empty string. Text should be in english or numeric."
)


class LlmTextModel:
    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str,
        max_tokens: int = 64,
        timeout_s: float = 20.0,
    ) -> None:
        if max_tokens < 1 or timeout_s <= 0:
            raise ValueError("max_tokens and timeout_s must be positive.")
        self.manifest = TextManifest(
            id=model,
            version="llm",
            family="llm",
            reports_confidence=False,
            inset=0.0,
        )
        self._base_url = base_url
        self._api_key = api_key
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s
        self._client = None

    def read_fields(self, fields: Sequence[TextField]) -> list[TextGuess]:
        client = self._client_open()
        return [TextGuess(text=_one(client, field, self.manifest.id, self._max_tokens), score=None) for field in fields]

    def _client_open(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=self._base_url, api_key=self._api_key, timeout=self._timeout_s)
        return self._client


def _one(client, field: TextField, model: str, max_tokens: int) -> str:
    if field.image.size == 0:
        return ""
    prompt = _PROMPT if not field.label else (
        f"{_PROMPT} This crop is form field '{field.label}'. Use the field name "
        "only as a hint for expected format; never invent or complete text that is not visible."
    )
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _data_url(field.image)}},
                ],
            }
        ],
    )
    text = (response.choices[0].message.content or "").strip()
    return text.strip('"').strip()


def _data_url(image) -> str:
    import cv2

    encoded, buffer = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not encoded:
        raise RuntimeError("Could not encode the field crop.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")
