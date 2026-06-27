"""
Vision model client for the Qwen3-VL deployment.

Wraps the OpenAI-compatible /chat/completions endpoint. Sends text + multiple
base64 image data URLs and returns parsed text / JSON. Includes retry/backoff
and robust JSON extraction (the model may wrap JSON in prose or code fences).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

from config import VisionConfig

# The openai SDK is the idiomatic client for OpenAI-compatible endpoints.
# Imported lazily so this module can be imported without the dep installed.
try:
    from openai import OpenAI  # type: ignore
    _HAS_OPENAI = True
except Exception:  # pragma: no cover - import guard
    OpenAI = None  # type: ignore
    _HAS_OPENAI = False


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class VisionClient:
    def __init__(self, cfg: Optional[VisionConfig] = None):
        self.cfg = cfg or VisionConfig()
        if not _HAS_OPENAI:
            raise RuntimeError(
                "The 'openai' package is required. Install with: pip install openai"
            )
        if not self.cfg.api_key:
            raise RuntimeError("VLLM_KEY is not set in the environment")
        self._client = OpenAI(
            base_url=self.cfg.base_url,
            api_key=self.cfg.api_key,
            timeout=self.cfg.request_timeout_s,
            max_retries=0,  # we implement our own retry loop below
        )

    # ------------------------------------------------------------------ #
    # Message construction
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_user_content(text: str, image_data_urls: List[str]) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": text}]
        for url in image_data_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})
        return content

    # ------------------------------------------------------------------ #
    # Core call
    # ------------------------------------------------------------------ #
    def complete(
        self,
        system_prompt: str,
        user_text: str,
        image_data_urls: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        image_data_urls = image_data_urls or []
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": self._build_user_content(user_text, image_data_urls)},
        ]

        last_err: Optional[Exception] = None
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                    temperature=self.cfg.temperature if temperature is None else temperature,
                    max_tokens=self.cfg.max_tokens if max_tokens is None else max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:  # network / API errors
                last_err = exc
                if attempt < self.cfg.max_retries:
                    time.sleep(self.cfg.retry_backoff_s * attempt)
        raise RuntimeError(f"Vision API call failed after {self.cfg.max_retries} attempts: {last_err}")

    # ------------------------------------------------------------------ #
    # JSON helpers
    # ------------------------------------------------------------------ #
    def complete_json(
        self,
        system_prompt: str,
        user_text: str,
        image_data_urls: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """Call the model and parse its output as JSON, tolerating wrappers."""
        raw = self.complete(
            system_prompt, user_text, image_data_urls, temperature, max_tokens
        )
        return extract_json(raw)


def extract_json(text: str) -> Any:
    """Best-effort extraction of a JSON object/array from model output."""
    if not text:
        raise ValueError("Empty model response")

    # 1) fenced code block
    fence = _JSON_FENCE_RE.search(text)
    candidates = []
    if fence:
        candidates.append(fence.group(1).strip())

    # 2) the whole string
    candidates.append(text.strip())

    # 3) first balanced { ... } or [ ... ]
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end != -1 and end > start:
            candidates.append(text[start : end + 1])

    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Could not parse JSON from model response: {text[:300]}...")
