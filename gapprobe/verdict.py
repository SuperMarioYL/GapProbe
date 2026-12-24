"""gapprobe/verdict.py — data models + verdict assembler for cross-layer attribution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from gapprobe.registry import MISCONFIG_DIVERGENCE_THRESHOLD

LayerName = Literal["chat_template", "sampling"]


@dataclass
class LayerVerdict:
    """One layer's diagnostic result."""

    layer: LayerName
    divergence_score: float  # 0..1, distance from known-good
    est_capability_loss_pct: float  # 0..100, calibrated per layer
    evidence: list[str] = field(default_factory=list)
    # True when every probe failed at the HTTP/transport level: no behavioral
    # check ran, so the result cannot attribute anything to the model config.
    inconclusive: bool = False

    @property
    def is_misconfigured(self) -> bool:
        return not self.inconclusive and self.divergence_score > MISCONFIG_DIVERGENCE_THRESHOLD


def transport_failure_verdict(layer: LayerName, failed_probe_count: int) -> LayerVerdict:
    """Verdict for a layer whose every probe failed at the HTTP/transport level.

    No behavioral check ran, so the server's failures must not be scored as
    model misconfiguration — the honest result is "inconclusive, fix the
    server first".
    """
    return LayerVerdict(
        layer=layer,
        divergence_score=0.0,
        est_capability_loss_pct=0.0,
        inconclusive=True,
        evidence=[
            f"all {failed_probe_count} probes failed with HTTP/transport errors — "
            "the server is failing requests, not attributable to model configuration"
        ],
    )


def protocol_failure_verdict(layer: LayerName, failed_probe_count: int) -> LayerVerdict:
    """Verdict for a layer whose probe run hit malformed 200 completions.

    A 200 response with no usable choice/content (an error envelope, content:
    null, or a non-object choice) never reached a behavioral check. Scoring it
    as a failed probe would fabricate capability loss for a response the model
    never produced, so the layer is inconclusive until the protocol failure is
    resolved.
    """
    return LayerVerdict(
        layer=layer,
        divergence_score=0.0,
        est_capability_loss_pct=0.0,
        inconclusive=True,
        evidence=[
            f"{failed_probe_count} probe(s) returned malformed completion responses "
            "(protocol failure) — layer result is inconclusive, not attributable to "
            "model configuration"
        ],
    )


@dataclass
class AttributionVerdict:
    """The cross-layer attribution verdict — the product's core primitive."""

    model: str
    endpoint: str
    layers: list[LayerVerdict] = field(default_factory=list)
    dominant_layer: str = ""
    total_estimated_loss_pct: float = 0.0
    one_liner: str = ""
    suggested_fix: str = ""

    def render(self) -> str:
        """Render the screenshot-able one-line verdict."""
        if not self.one_liner:
            self._assemble()
        return self.one_liner

    def _assemble(self) -> None:
        if not self.layers:
            self.one_liner = f"{self.model}: no probes ran — check endpoint {self.endpoint}"
            return
        if all(v.inconclusive for v in self.layers):
            # Every probe died at the HTTP level: no layer was actually
            # probed, so neither a loss estimate nor a layer attribution
            # would be honest.
            self.one_liner = (
                f"{self.model}: probe run failed — server errors on every "
                f"probe at {self.endpoint}; resolve those first, then re-run"
            )
            return
        self.total_estimated_loss_pct = round(
            sum(v.est_capability_loss_pct for v in self.layers), 1
        )
        if self.total_estimated_loss_pct <= 0:
            self.dominant_layer = ""
            inconclusive = [v for v in self.layers if v.inconclusive]
            if inconclusive:
                # One layer never ran a behavioral check (every probe failed at
                # the HTTP/transport level): saying "configuration looks
                # correct" would erase that gap.
                names = ", ".join(v.layer for v in inconclusive)
                self.one_liner = (
                    f"{self.model}: probe run failed — layer(s) {names} could not "
                    f"be probed at {self.endpoint}; resolve server errors, then re-run"
                )
                return
            # No layer is misconfigured: naming a "dominant" culprit at ~0%
            # loss would be a phantom diagnosis.
            self.one_liner = (
                f"{self.model}: no significant capability gap detected — "
                f"configuration looks correct"
            )
            return
        dom = max(self.layers, key=lambda v: v.est_capability_loss_pct)
        self.dominant_layer = dom.layer
        detail = dom.evidence[0] if dom.evidence else "unspecified divergence"
        self.one_liner = (
            f"{self.model}: ~{int(self.total_estimated_loss_pct)}% capability loss "
            f"— dominant layer={self.dominant_layer} ({detail}). "
            f"Fix: {self.suggested_fix}"
        )


def assemble_verdict(
    model: str,
    endpoint: str,
    layer_verdicts: list[LayerVerdict],
    suggested_fix: str = "",
) -> AttributionVerdict:
    """Assemble layer verdicts into a cross-layer attribution verdict."""
    v = AttributionVerdict(
        model=model,
        endpoint=endpoint,
        layers=layer_verdicts,
        suggested_fix=suggested_fix,
    )
    v._assemble()
    return v
