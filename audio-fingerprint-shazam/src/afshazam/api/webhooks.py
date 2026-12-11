"""Outbound webhooks: notify external URLs when indexing or recognition finishes.

Configured via ``WEBHOOK_URLS`` (comma-separated). Delivery is fire-and-forget
from a background thread with bounded retries; failures are logged, never
raised into the request path.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

from ..config import get_settings
from ..logging_setup import get_logger

logger = get_logger(__name__)


def _deliver(url: str, payload: dict[str, Any]) -> None:
    settings = get_settings()
    body = json.dumps(payload).encode("utf-8")
    attempts = 1 + max(0, settings.webhook_max_retries)
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "afshazam-webhook/1.0",
                    "X-Event": str(payload.get("event", "")),
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=settings.webhook_timeout_seconds) as resp:
                logger.info("webhook delivered", extra={
                    "url": url, "event": payload.get("event"), "status": resp.status,
                })
                return
        except Exception as exc:  # noqa: BLE001 — never propagate into request path
            logger.warning("webhook attempt %d/%d failed for %s: %s",
                           attempt + 1, attempts, url, exc)
    logger.error("webhook permanently failed", extra={"url": url, "event": payload.get("event")})


def fire_webhook(event: str, payload: dict[str, Any]) -> None:
    """POST ``{"event": event, ...payload}`` to every configured webhook URL.

    Spawns a daemon thread so the calling route is never blocked; safe to call
    from sync route handlers running in the threadpool.
    """
    urls = [u.strip() for u in get_settings().webhook_urls.split(",") if u.strip()]
    if not urls:
        return
    body = {"event": event, **payload}

    def _run() -> None:
        for url in urls:
            _deliver(url, body)

    threading.Thread(target=_run, daemon=True, name=f"webhook-{event}").start()


__all__ = ["fire_webhook"]
