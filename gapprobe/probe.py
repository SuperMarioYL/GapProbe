"""gapprobe/probe.py — HTTP probe engine against a local OpenAI-compatible server."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from gapprobe.registry import ProbeSpec, match_model, get_entry


@dataclass
class ProbeResult:
    """Result of running a single behavioral probe."""

    probe_id: str
    response_text: str
    success: bool  # did the probe check pass?
    detail: str = ""
    # The probe never reached a behavioral check (connection error, HTTP 4xx/5xx,
    # unparseable body): a server-side failure, not a model-behavior signal.
    transport_error: bool = False
    # The server answered 200 but with no usable choice/content (error
    # envelope, content: null, non-object choice): a protocol failure, scored
    # like a transport error and never as a failed behavioral probe.
    protocol_error: bool = False


def all_transport_errors(results: list[ProbeResult]) -> bool:
    """True when every probe failed at the HTTP/transport level."""
    return bool(results) and all(r.transport_error for r in results)


def _message_text(message: object) -> str | None:
    """Return a completion message's text, or None when it carries none.

    "content" is a string in the classic OpenAI chat response, None for a legal
    tool-calling reply, and a list of {"type": "text", "text": ...} parts in the
    newer format. Anything else has no text to check against.
    """
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "".join(parts) if parts else None
    return None


def _completion_text(data: object) -> str | None:
    """Return the first choice's message text, or None for an unusable body.

    A 200 response with no choices (gateway error envelope) or no message text
    never reached a behavioral check, so it must not be scored as one.
    """
    if not isinstance(data, dict):
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    return _message_text(choice.get("message"))


class ProbeEngine:
    """Sends behavioral probes to a local OpenAI-compatible server."""

    def __init__(
        self,
        endpoint: str,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.endpoint = endpoint.rstrip("/")
        # `transport` lets tests serve canned /v1/models, /v1/chat/completions
        # and /props responses via httpx.MockTransport without a live server.
        self.client = httpx.Client(timeout=timeout, transport=transport)
        self.model_key: str | None = None
        self.model_id: str = ""

    def detect_model(self) -> str:
        """GET /v1/models, match against the registry. Returns the registry key."""
        resp = self.client.get(f"{self.endpoint}/v1/models")
        resp.raise_for_status()
        data = resp.json()
        models = data.get("data") or []
        if not models:
            raise RuntimeError("No models returned from /v1/models")
        # OpenAI facades (LiteLLM, Ollama) and multi-model servers list several
        # ids; the first one is not necessarily a model we know.
        served = [m.get("id", "") for m in models if isinstance(m, dict)]
        for model_id in served:
            key = match_model(model_id)
            if key is not None:
                self.model_id = model_id
                self.model_key = key
                return key
        raise RuntimeError(
            f"No supported model served at {self.endpoint}/v1/models "
            f"(served: {', '.join(served) or 'none'}). "
            "Supported families: Qwen3, DeepSeek."
        )

    def run_probe(self, probe: ProbeSpec) -> ProbeResult:
        """Send a single behavioral probe and check the response."""
        payload = {
            "model": self.model_id,
            "messages": probe.messages,
            "max_tokens": 128,
        }
        if not probe.use_served_sampler:
            # Deterministic for probe consistency. Sampling probes omit this so
            # the server's configured default sampler applies.
            payload["temperature"] = 0.0
        try:
            resp = self.client.post(
                f"{self.endpoint}/v1/chat/completions",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            # First line only: httpx.HTTPStatusError's message spans several
            # lines (including an MDN explanation URL) and would otherwise
            # leak into the one-line verdict.
            return ProbeResult(
                probe_id=probe.probe_id,
                response_text="",
                success=False,
                detail=f"HTTP error: {str(exc).splitlines()[0]}",
                transport_error=True,
            )

        text = _completion_text(data)
        if text is None:
            return ProbeResult(
                probe_id=probe.probe_id,
                response_text="",
                success=False,
                detail="malformed completion response: no usable choice/content",
                transport_error=True,
                protocol_error=True,
            )
        text = text.strip()
        success = True
        detail = ""
        if probe.expected_substring and probe.expected_substring.lower() not in text.lower():
            success = False
            detail = f"expected '{probe.expected_substring}' not found in response"
        if probe.expected_not_substring and probe.expected_not_substring.lower() in text.lower():
            success = False
            detail = f"unexpected '{probe.expected_not_substring}' found in response"

        return ProbeResult(
            probe_id=probe.probe_id,
            response_text=text[:200],
            success=success,
            detail=detail,
        )

    def fetch_served_defaults(self) -> dict[str, float] | None:
        """Fetch the server's default sampler settings, when it exposes them.

        llama.cpp's llama-server serves GET /props with a
        default_generation_settings object carrying temperature / top_p /
        repeat_penalty. Servers without /props (e.g. vLLM) or without the
        field return None, and the sampling layer falls back to behavioral
        probes only.
        """
        try:
            resp = self.client.get(f"{self.endpoint}/props")
            resp.raise_for_status()
            settings = resp.json().get("default_generation_settings")
        except Exception:
            return None
        if not isinstance(settings, dict):
            return None
        served = {
            param: float(settings[param])
            for param in ("temperature", "top_p", "repeat_penalty")
            if isinstance(settings.get(param), (int, float))
        }
        return served or None

    def run_probes(self, probes: list[ProbeSpec]) -> list[ProbeResult]:
        """Run a list of probes with throttling."""
        results = []
        for probe in probes:
            results.append(self.run_probe(probe))
            time.sleep(0.3)  # gentle throttle
        return results

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
