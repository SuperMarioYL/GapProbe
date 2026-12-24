"""tests/test_protocol_errors.py — completion payloads that are not usable text.

An OpenAI-compatible server may legally answer with "content": null (a
tool-calling reply), with content as a list of text parts, or with a 200 error
envelope that carries no choice at all. None of those is a model-behavior
signal, and none may crash the run or be scored as misconfiguration.

All HTTP interactions go through httpx.MockTransport, so no live server is
needed.
"""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

from gapprobe.cli import app
from gapprobe.layers.chat_template import ChatTemplateLayer
from gapprobe.layers.sampling import SamplingLayer
from gapprobe.probe import ProbeEngine, ProbeSpec
from gapprobe.registry import REGISTRY

# Canonical replies keyed by the probe's last user message (shared fixture).
from test_sampling_defaults import _REPLIES  # noqa: I001

runner = CliRunner()

_PROBE = ProbeSpec(
    probe_id="ct_tool_call_format",
    messages=[{"role": "user", "content": "hi"}],
    check="",
    expected_substring='"name"',
)


def _engine(chat_body: dict, models: list[dict] | None = None) -> ProbeEngine:
    """Engine whose /v1/models serves `models` and whose completions reply with
    `chat_body`."""

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            served = models if models is not None else [{"id": "Qwen3-32B"}]
            return httpx.Response(200, json={"data": served})
        if request.url.path == "/props":
            return httpx.Response(404)
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, json=chat_body)
        return httpx.Response(404)

    return ProbeEngine("http://mock", transport=httpx.MockTransport(handle))


# Two chat-template probes among the six that answer with a malformed 200
# completion in the mixed scenarios; the remaining probes answer canonically.
_MIXED_FAILING = {
    "Call the get_weather tool for Tokyo. Reply with ONLY the tool call JSON.",
    "What is my name? Reply with ONLY the name.",
}

# The sampling-layer equivalent: two of the six sampling probes malformed,
# the other four canonical.
_SAMPLING_MIXED_FAILING = {
    "What is 2+2? Reply with ONLY the number.",
    'Reply with this exact JSON: {"result": true}. Nothing else.',
}


def _mixed_engine(
    malformed_body: dict | None, failing: set[str] | None = None
) -> ProbeEngine:
    """Engine serving canonical replies except for `failing`, which answer
    with `malformed_body` (or canonically when it is None)."""

    failing = _MIXED_FAILING if failing is None else failing

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen3-32B"}]})
        if request.url.path == "/props":
            return httpx.Response(404)
        if request.url.path == "/v1/chat/completions":
            user = json.loads(request.content)["messages"][-1]["content"]
            if malformed_body is not None and user in failing:
                return httpx.Response(200, json=malformed_body)
            reply = _REPLIES.get(user, "ok")
            return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})
        return httpx.Response(404)

    return ProbeEngine("http://mock", transport=httpx.MockTransport(handle))


def _assert_protocol_inconclusive(verdict) -> None:
    assert verdict.inconclusive is True
    assert verdict.divergence_score == 0.0
    assert verdict.est_capability_loss_pct == 0.0
    assert verdict.is_misconfigured is False
    assert "protocol" in verdict.evidence[0].lower()
    assert "malformed" in verdict.evidence[0].lower()
    assert not any("not found" in e for e in verdict.evidence)


class TestContentNormalisation:
    def test_null_content_with_tool_calls_is_a_protocol_failure(self):
        # OpenAI-legal tool-calling reply: content is null, tool_calls carries
        # the answer. v0.3.0 raised AttributeError out of run_probe.
        engine = _engine(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                            ],
                        }
                    }
                ]
            }
        )
        result = engine.run_probe(_PROBE)
        engine.close()
        assert result.transport_error is True
        assert result.success is False
        assert "no usable" in result.detail

    def test_parts_content_is_concatenated_and_checked(self):
        engine = _engine(
            {"choices": [{"message": {"content": [{"type": "text", "text": '{"name": "ok"}'}]}}]}
        )
        result = engine.run_probe(_PROBE)
        engine.close()
        assert result.transport_error is False
        assert result.success is True
        assert result.response_text == '{"name": "ok"}'

    def test_error_envelope_is_not_scored_as_misconfiguration(self):
        # A 200 body without choices (gateway / OOM error envelope) used to
        # become one failed behavioral probe: divergence 1.0, loss 47.0%.
        engine = _engine({"error": {"message": "context length exceeded"}})
        verdict = ChatTemplateLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        assert verdict.inconclusive is True
        assert verdict.divergence_score == 0.0
        assert verdict.est_capability_loss_pct == 0.0
        assert verdict.is_misconfigured is False

    def test_malformed_response_detail_is_single_line(self):
        engine = _engine({"error": {"message": "context length exceeded"}})
        result = engine.run_probe(_PROBE)
        engine.close()
        assert "\n" not in result.detail
        assert result.protocol_error is True
        assert result.transport_error is True


class TestMixedProtocolFailures:
    """Unusable 200 completions mixed with passing probes must not be scored
    as behavioral failures."""

    def test_mixed_error_envelopes_make_layer_inconclusive(self):
        engine = _mixed_engine({"error": {"message": "context length exceeded"}})
        verdict = ChatTemplateLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        _assert_protocol_inconclusive(verdict)

    def test_mixed_null_contents_make_layer_inconclusive(self):
        engine = _mixed_engine({"choices": [{"message": {"content": None}}]})
        verdict = ChatTemplateLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        _assert_protocol_inconclusive(verdict)

    def test_all_canonical_replies_stay_clean(self):
        engine = _mixed_engine(None)
        verdict = ChatTemplateLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        assert verdict.inconclusive is False
        assert verdict.divergence_score == 0.0
        assert verdict.is_misconfigured is False


class TestMixedProtocolFailuresSampling:
    """The same malformed-completion rule applies to the sampling layer."""

    def test_mixed_error_envelopes_make_sampling_layer_inconclusive(self):
        engine = _mixed_engine(
            {"error": {"message": "context length exceeded"}},
            failing=_SAMPLING_MIXED_FAILING,
        )
        verdict = SamplingLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        _assert_protocol_inconclusive(verdict)

    def test_mixed_null_contents_make_sampling_layer_inconclusive(self):
        engine = _mixed_engine(
            {"choices": [{"message": {"content": None}}]},
            failing=_SAMPLING_MIXED_FAILING,
        )
        verdict = SamplingLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        _assert_protocol_inconclusive(verdict)

    def test_all_canonical_sampling_stays_clean(self):
        engine = _mixed_engine(None, failing=_SAMPLING_MIXED_FAILING)
        verdict = SamplingLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        assert verdict.inconclusive is False
        assert verdict.divergence_score == 0.0
        assert verdict.is_misconfigured is False

    def test_all_malformed_sampling_is_inconclusive(self):
        engine = _engine({"error": {"message": "context length exceeded"}})
        verdict = SamplingLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        assert verdict.inconclusive is True
        assert verdict.divergence_score == 0.0


class TestNonDictChoices:
    @pytest.mark.parametrize("body", [
        {"choices": [None]},
        {"choices": ["upstream error"]},
    ])
    def test_non_dict_choice_is_a_protocol_failure(self, body):
        engine = _engine(body)
        result = engine.run_probe(_PROBE)
        engine.close()
        assert result.success is False
        assert result.transport_error is True
        assert result.protocol_error is True
        assert result.detail == "malformed completion response: no usable choice/content"

    def test_layer_inconclusive_on_non_dict_choices(self):
        engine = _engine({"choices": [None]})
        verdict = ChatTemplateLayer().run(engine, REGISTRY["qwen3"], "qwen3")
        engine.close()
        assert verdict.inconclusive is True
        assert verdict.divergence_score == 0.0
        assert verdict.est_capability_loss_pct == 0.0


class TestMultiModelDetection:
    def test_supported_model_is_found_after_an_unrelated_one(self):
        engine = _engine(
            {"choices": [{"message": {"content": "ok"}}]},
            models=[{"id": "llama-3-70b"}, {"id": "Qwen3-32B"}],
        )
        assert engine.detect_model() == "qwen3"
        assert engine.model_id == "Qwen3-32B"
        engine.close()

    def test_no_supported_model_lists_what_was_served(self):
        engine = _engine(
            {"choices": [{"message": {"content": "ok"}}]},
            models=[{"id": "llama-3-70b"}, {"id": "mistral-7b"}],
        )
        with pytest.raises(RuntimeError) as excinfo:
            engine.detect_model()
        engine.close()
        message = str(excinfo.value)
        assert "llama-3-70b" in message
        assert "Qwen3" in message and "DeepSeek" in message
        assert "v0.1" not in message


class TestCliEndToEnd:
    def test_null_content_server_reports_probe_run_failure(self, monkeypatch):
        monkeypatch.setattr(
            "gapprobe.probe.ProbeEngine",
            lambda endpoint: _engine({"choices": [{"message": {"content": None}}]}),
        )
        result = runner.invoke(app, ["probe", "--endpoint", "http://localhost:8080"])
        assert result.exit_code == 0
        assert "probe run failed" in result.output
        assert "capability loss" not in result.output
        assert "Traceback" not in result.output

    def test_mixed_malformed_server_prints_no_capability_loss(self, monkeypatch):
        monkeypatch.setattr(
            "gapprobe.probe.ProbeEngine",
            lambda endpoint: _mixed_engine({"error": {"message": "context length exceeded"}}),
        )
        result = runner.invoke(app, ["probe", "--endpoint", "http://localhost:8080"])
        assert result.exit_code == 0
        assert "capability loss" not in result.output
        assert "--chat-template qwen3" not in result.output
        assert "Traceback" not in result.output
