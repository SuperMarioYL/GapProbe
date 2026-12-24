"""gapprobe/layers/sampling.py — sampling-layer attribution probe."""

from __future__ import annotations

from gapprobe.probe import ProbeEngine, ProbeResult, all_transport_errors
from gapprobe.registry import (
    SERVED_MISMATCH_FLOOR,
    ModelEntry,
    SamplerDefaults,
    calibrate_loss,
)
from gapprobe.verdict import LayerVerdict, protocol_failure_verdict, transport_failure_verdict

_SAMPLER_PARAMS = ("temperature", "top_p", "repeat_penalty")


def diff_sampler_defaults(
    served: dict[str, float],
    canonical_defaults: SamplerDefaults,
    tol: float = 0.05,
) -> tuple[list[str], int]:
    """Diff served sampler defaults against the canonical registry entry.

    Returns (mismatch evidence lines, number of params compared). Values within
    `tol` of canonical count as matching — servers round-trip floats (llama.cpp
    /props reports 0.8 as 0.800000011920929). Only params present in `served`
    are compared.
    """
    canonical = {
        "temperature": canonical_defaults.temperature,
        "top_p": canonical_defaults.top_p,
        "repeat_penalty": canonical_defaults.repeat_penalty,
    }
    mismatches: list[str] = []
    checked = 0
    for name in _SAMPLER_PARAMS:
        if name not in served:
            continue
        checked += 1
        served_value = served[name]
        canonical_value = canonical[name]
        if abs(served_value - canonical_value) > tol:
            mismatches.append(
                f"served {name}={served_value:g} differs from canonical {canonical_value:g}"
            )
    return mismatches, checked


class SamplingLayer:
    """Probes the sampling layer: detects mis-set temperature/top_p/repeat_penalty."""

    LAYER_NAME = "sampling"

    def run(self, engine: ProbeEngine, entry: ModelEntry, model_key: str) -> LayerVerdict:
        results: list[ProbeResult] = engine.run_probes(entry.sampling_probes)
        # A malformed 200 completion is a protocol failure, not a behavioral
        # miss: scoring it would fabricate capability loss for a response the
        # model never produced. Check it before any behavioral scoring.
        protocol_failures = [r for r in results if r.protocol_error]
        if protocol_failures:
            return protocol_failure_verdict(self.LAYER_NAME, len(protocol_failures))
        served = engine.fetch_served_defaults()
        served_evidence = None
        if served is not None:
            served_evidence = diff_sampler_defaults(served, entry.canonical_sampler)
        if all_transport_errors(results) and not (served_evidence and served_evidence[0]):
            # No behavioral check ran and /props agrees with the canonical
            # sampler (or is unavailable): nothing here attributes to the
            # model configuration. A served mismatch still goes through
            # _build_verdict — it is direct evidence on its own.
            return transport_failure_verdict(self.LAYER_NAME, len(results))
        return self._build_verdict(results, model_key, served_evidence)

    def _build_verdict(
        self,
        results: list[ProbeResult],
        model_key: str,
        served_evidence: tuple[list[str], int] | None = None,
    ) -> LayerVerdict:
        # (mismatch lines, params compared) from /props, when the server
        # exposed its default sampler; None = behavioral probes only.
        # Transport-error probes never reached a behavioral check, so they are
        # excluded from both the miss count and the behavioral denominator.
        behavioral = [r for r in results if not r.transport_error]
        failed = [r for r in behavioral if not r.success]
        behavioral_divergence = len(failed) / len(behavioral) if behavioral else 0.0
        evidence = [
            f"{r.probe_id}: {r.detail or 'passed'}"
            + (f" — resp='{r.response_text[:60]}'..." if r.response_text else "")
            for r in failed
        ]
        mismatches: list[str] = []
        if served_evidence is not None:
            mismatches, _checked = served_evidence
            # Matching params never enter the behavioral ratio: they are not
            # probe behavior and would dilute a real failure.
            if mismatches:
                # Named-param evidence first: it points straight at the bad setting.
                evidence = mismatches + evidence
            else:
                evidence.insert(0, "served sampler defaults match the canonical registry")
        if not evidence:
            evidence = ["all sampling probes passed — sampler appears correctly configured"]
        divergence = behavioral_divergence
        if mismatches:
            # A served default that differs from canonical is the
            # misconfiguration observed directly, not probe noise — it must
            # not be diluted below the misconfiguration threshold by passing
            # behavioral probes.
            divergence = max(divergence, SERVED_MISMATCH_FLOOR)
        loss_pct = calibrate_loss(self.LAYER_NAME, divergence, model_key)
        return LayerVerdict(
            layer=self.LAYER_NAME,
            divergence_score=round(divergence, 3),
            est_capability_loss_pct=loss_pct,
            evidence=evidence,
        )
