"""Production middleware: API keys, rate limiting, request IDs.

All three are configurable via settings and default to *off* (or generous)
so development stays frictionless:

* ``API_KEYS`` — comma-separated keys; empty disables auth. Keys are sent
  as ``Authorization: Bearer <key>`` or ``X-API-Key: <key>``. Health and
  docs endpoints stay public.
* ``RATE_LIMIT_PER_MINUTE`` — requests/minute per API key (or per client
  IP when auth is off). ``0`` disables limiting. In-memory token bucket —
  good enough for a single process; use Redis for multi-worker deployments.
* ``X-Request-ID`` — generated per request (or trusted from the client),
  echoed in the response and attached to every log record as ``request_id``.
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ..config import get_settings
from ..logging_setup import get_logger, set_request_id

logger = get_logger(__name__)

# Endpoints that never require auth or rate limiting.
_PUBLIC_PATHS = {"/health", "/docs", "/redoc", "/openapi.json"}


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Assign/propagate ``X-Request-ID`` and tag log records with it."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        token = set_request_id(request_id)
        try:
            response = await call_next(request)
        finally:
            from ..logging_setup import _request_id_var

            _request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Bearer-token / X-API-Key authentication (opt-in via ``API_KEYS``)."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        settings = get_settings()
        keys = [k.strip() for k in settings.api_keys.split(",") if k.strip()]
        if not keys or request.url.path in _PUBLIC_PATHS:
            return await call_next(request)

        provided = request.headers.get("x-api-key") or ""
        if not provided:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()

        if provided not in keys:
            logger.warning("rejected request: bad or missing API key",
                           extra={"path": request.url.path,
                                  "request_id": getattr(request.state, "request_id", "")})
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
                headers={"WWW-Authenticate": "Bearer"},
            )
        # Tag the request with the (hashed) key id for per-key rate limiting.
        request.state.api_key_id = provided[:8]
        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-key (or per-IP) sliding-window request limiter."""

    def __init__(self, app) -> None:
        super().__init__(app)
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        settings = get_settings()
        limit = settings.rate_limit_per_minute
        if limit <= 0 or request.url.path in _PUBLIC_PATHS:
            return await call_next(request)

        client = getattr(request.state, "api_key_id", None) or (
            request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )
        now = time.monotonic()
        window = self._hits[client]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= limit:
            retry_after = int(60.0 - (now - window[0])) + 1
            logger.warning("rate limit exceeded", extra={"client": client,
                           "request_id": getattr(request.state, "request_id", "")})
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit of {limit} req/min exceeded"},
                headers={"Retry-After": str(retry_after)},
            )
        window.append(now)
        return await call_next(request)


__all__ = ["APIKeyMiddleware", "RateLimitMiddleware", "RequestIDMiddleware"]
