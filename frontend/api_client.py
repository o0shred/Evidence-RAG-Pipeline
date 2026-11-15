"""Shared backend connection settings for the Streamlit pages."""

import os
from typing import Dict

API_URL = os.getenv("API_URL", "http://localhost:8000")
# Sent as X-API-Key when the backend has API_KEY configured.
API_KEY = os.getenv("API_KEY", "")
# (connect, read) seconds. The read timeout applies between SSE events, so it
# must exceed the slowest single pipeline step, not the whole request.
REQUEST_TIMEOUT = (5, float(os.getenv("API_READ_TIMEOUT", "150")))


def api_headers(extra: Dict[str, str] | None = None) -> Dict[str, str]:
    """Build request headers, including the API key when one is configured."""
    headers = dict(extra or {})
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers
