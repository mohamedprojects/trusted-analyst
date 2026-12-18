"""Tracing for TrustedAnalyst: Langfuse implementation of the `Tracer` protocol."""

from trusted_analyst.observability.factory import get_tracer
from trusted_analyst.observability.langfuse_tracer import LangfuseTracer

__all__ = ["LangfuseTracer", "get_tracer"]
