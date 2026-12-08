"""Lightweight OpenTelemetry-compatible Request Span Tracer."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Dict, Generator, List

from app.models import SpanRecord


class RequestTracer:
    """Collects fine-grained latency & metadata spans across a single QA request."""

    def __init__(self) -> None:
        self.spans: List[SpanRecord] = []

    @contextmanager
    def span(self, name: str, **initial_attrs: Any) -> Generator[Dict[str, Any], None, None]:
        attrs: Dict[str, Any] = dict(initial_attrs)
        t0 = time.perf_counter()
        status = "ok"
        try:
            yield attrs
        except Exception as exc:
            status = "error"
            attrs["error"] = str(exc)
            raise
        finally:
            dur = round((time.perf_counter() - t0) * 1000.0, 3)
            self.spans.append(
                SpanRecord(
                    span_name=name,
                    duration_ms=dur,
                    status=status,  # type: ignore[arg-type]
                    attributes=attrs,
                )
            )
