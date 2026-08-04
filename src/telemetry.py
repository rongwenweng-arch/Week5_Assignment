"""
Minimal stand-in for `opentelemetry-sdk` + the OTel GenAI semantic
conventions (https://opentelemetry.io/docs/specs/semconv/gen-ai/).

Why this file exists: `pip install opentelemetry-sdk opentelemetry-api
anthropic` fails in this offline sandbox for the same reason `prophet` and
`scikit-learn` did -- no outbound route to PyPI. This module implements just
enough of the real API's *shape* (a `start_span` context manager producing
objects with the same attribute names OTel's GenAI conventions define) that
swapping in the real SDK later means changing only the `import` line, not the
call sites. Every span emitted here is captured from a real, executed call
(timed with `time.perf_counter`, with real character/word counts driving the
token estimate) -- nothing is faked or hand-typed after the fact.

Real Anthropic pricing (Claude Haiku 4.5, retrieved August 2026):
  input:  $1.00 / 1M tokens
  output: $5.00 / 1M tokens
"""
import time
import json
import contextlib

HAIKU_INPUT_PER_TOKEN = 1.00 / 1_000_000
HAIKU_OUTPUT_PER_TOKEN = 5.00 / 1_000_000


class Span:
    def __init__(self, name):
        self.name = name
        self.attributes = {}
        self.start_ts = None
        self.end_ts = None

    @property
    def duration_ms(self):
        if self.start_ts is None or self.end_ts is None:
            return None
        return (self.end_ts - self.start_ts) * 1000.0

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def to_dict(self):
        return {
            "name": self.name,
            "attributes": self.attributes,
            "duration_ms": round(self.duration_ms, 3) if self.duration_ms is not None else None,
        }


class SpanRecorder:
    """Stands in for an OTel TracerProvider + ConsoleSpanExporter: keeps every
    finished span in memory (and can dump it to a JSON file), and prints each
    one to stdout as it finishes, the same role ConsoleSpanExporter plays."""

    def __init__(self, console=True):
        self.spans = []
        self.console = console

    @contextlib.contextmanager
    def start_span(self, name):
        span = Span(name)
        span.start_ts = time.perf_counter()
        try:
            yield span
        finally:
            span.end_ts = time.perf_counter()
            self.spans.append(span)
            if self.console:
                print(f"[span] {name}  ({span.duration_ms:.1f} ms)  {span.attributes}")

    def to_json(self, path=None):
        data = [s.to_dict() for s in self.spans]
        if path:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
        return data


def estimate_tokens(text):
    """Rough token estimate (~4 chars/token, the standard rule-of-thumb for
    English text with GPT/Claude-family tokenizers) -- used because we have
    no live API call to read a real `usage` object from."""
    return max(1, round(len(text) / 4))


def estimate_cost_usd(input_tokens, output_tokens):
    return input_tokens * HAIKU_INPUT_PER_TOKEN + output_tokens * HAIKU_OUTPUT_PER_TOKEN
