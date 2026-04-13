"""OpenAI Vision client with structured output via response_format.

Why response_format=json_schema: tells the model to return strictly typed
JSON matching our Pydantic schema. Eliminates "the model returned a markdown
code block again" failures.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from .parser import Decision, ParsedScreenshot, decide

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a strict bank-payment screenshot verifier for Ukrainian banking apps (Monobank, PrivatBank, Sense, A-Bank, etc.).

Given an image, extract structured payment data. Be cautious:
- Set is_payment_screenshot=false if the image shows a transaction list, balance screen, or anything other than a single completed transfer receipt.
- Set confidence < 0.5 if the image is blurry, partially cropped, or has UI elements you don't recognise.
- Add warnings like "image looks edited" or "amount partially obscured" when applicable.
- For amounts, ignore commission/fee lines — extract the principal transferred amount only.
- For card last4, extract digits of the RECIPIENT card (the one that received money), not the sender.
- For transfer_time_iso, use ISO-8601 with timezone. If only "today 14:30" is shown, infer the date from context.

Return strictly valid JSON matching the schema. No prose, no markdown."""


class ScreenshotVerifier:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_sec: float = 45.0,
    ) -> None:
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is required")
        self._client = AsyncOpenAI(
            api_key=key,
            timeout=httpx.Timeout(timeout_sec),
            max_retries=2,
        )
        self._model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    async def parse_image(
        self,
        *,
        image_bytes: bytes | None = None,
        image_path: str | Path | None = None,
        mime_type: str = "image/jpeg",
    ) -> ParsedScreenshot:
        if image_bytes is None and image_path is None:
            raise ValueError("provide image_bytes or image_path")
        if image_bytes is None:
            image_bytes = Path(image_path).read_bytes()  # type: ignore[arg-type]

        b64 = base64.b64encode(image_bytes).decode()
        data_url = f"data:{mime_type};base64,{b64}"

        response = await self._client.chat.completions.create(
            model=self._model,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "ParsedScreenshot",
                    "strict": True,
                    "schema": _json_schema(),
                },
            },
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract payment data from this screenshot."},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            temperature=0.0,
            max_tokens=400,
        )
        raw = response.choices[0].message.content or "{}"
        try:
            return ParsedScreenshot.model_validate_json(raw)
        except Exception:
            log.warning("Model returned non-conforming JSON: %s", raw[:500])
            return ParsedScreenshot(is_payment_screenshot=False, confidence=0.0,
                                    warnings=["model returned malformed json"])

    @staticmethod
    def decide(
        parsed: ParsedScreenshot,
        *,
        expected_amount_uah: float,
        expected_recipient_card_last4: str | None = None,
    ) -> Decision:
        return decide(
            parsed,
            expected_amount_uah=expected_amount_uah,
            expected_recipient_card_last4=expected_recipient_card_last4,
        )


def _json_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "is_payment_screenshot",
            "amount_uah",
            "recipient_card_last4",
            "transfer_time_iso",
            "bank_hint",
            "confidence",
            "warnings",
        ],
        "properties": {
            "is_payment_screenshot": {"type": "boolean"},
            "amount_uah": {"type": ["number", "null"]},
            "recipient_card_last4": {"type": ["string", "null"]},
            "transfer_time_iso": {"type": ["string", "null"]},
            "bank_hint": {"type": ["string", "null"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "warnings": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    }
