# -*- coding: utf-8 -*-
"""Small JSON parsing helpers shared across modules."""

from __future__ import annotations

import json
from typing import Any


def extract_json_object(text: str) -> dict[str, Any] | None:
    """
    Best-effort extraction of a JSON object from model output.

    - Accepts a raw string which might be:
      - a pure JSON object, or
      - JSON with extra prefixes/suffixes (e.g. reasoning), or
      - non-JSON text (returns None).
    """
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None

