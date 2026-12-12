"""Current assessments and usage advice over immutable historical lever evidence.

No voting, pooled p-values, or population claim from replication counts. The record
keeps its original status for byte-stable identity; consumers show this separate view.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from nrly.artifacts import MAX_MANIFEST_BYTES, read_local_file, write_immutable
from nrly.contracts import Contract, NrlyError, canonical_json, digest
from nrly.evaluation.statistics import bounded_mean_interval
from nrly.lever_contracts import LeverEntry, RefereeVerdict

Standing = Literal[
    "unassessed", "inconclusive", "supported", "contested", "contradicted", "harmful"
]
Outcome = Literal[
    "inconclusive", "supported", "contradicted", "harmful", "incomplete", "legacy", "fixture"
]
UsageAction = Literal[
    "continue_research", "shadow_evaluation_only", "resolve_conflict", "retain_original"
]
_HASH = r"^[0-9a-f]{64}$"


class EvidenceAssessment(Contract):
    evidence_digest: str = Field(pattern=_HASH)
    study_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    context: str | None = Field(pattern=_HASH)
    holdout_digest: str = Field(pattern=_HASH)
    runtime_fingerprint: str = Field(pattern=_HASH)
    outcome: Outcome
    reason: str


class UsageDecision(Contract):
    policy: Literal["nrly-research-usage/1"] = "nrly-research-usage/1"
    action: UsageAction
    promotion_authorized: Literal[False] = False
    reason: str


class _AssessmentContent(Contract):
    schema_version: Literal["nrly-lever-assessment/1"] = "nrly-lever-assessment/1"
    policy: Literal["nrly-evidence-policy/1"] = "nrly-evidence-policy/1"
    entry_id: str = Field(pattern=_HASH)
    standing: Standing
    reason: str
    evidence: tuple[EvidenceAssessment, ...] = Field(max_length=65)
    usage: UsageDecision
    evidence_groups: int = Field(ge=0)
    assumptions: tuple[str, ...] = (
        "Cases are independent draws from the declared task distribution; not verified by nrly.",
        "Candidate and sample size were fixed before evaluation; no optional stopping.",
        "Coverage is per study, not across a map, repeated studies, or adaptive searches.",
        "A holdout reused to select candidates does not provide fresh confirmation.",
        "Different runtime or holdout hashes do not prove independent experiments.",
        "Checksums establish integrity, not authenticity of imported evidence.",
    )


class LeverAssessment(_AssessmentContent):
    id: str = Field(pattern=_HASH)

    @model_validator(mode="after")
    def checksum(self) -> LeverAssessment:
        content = _AssessmentContent.model_validate(self.model_dump(exclude={"id"}))
        if digest(content) != self.id:
            raise ValueError("assessment content does not match its identity")
        return self


def assess_evidence(record: RefereeVerdict) -> EvidenceAssessment:
    """Re-derive conclusions from bounds, not the historical verdict's boolean flags."""
    record = RefereeVerdict.model_validate(record.model_dump())
    outcome: Outcome = "inconclusive"
    reason = "The recorded evidence does not establish the full improvement claim."
    rule, report = record.inference_rule, record.assessment
    if record.final_error_code is not None:
        outcome, reason = "incomplete", "Execution did not complete; no scientific conclusion."
    elif report.scope != "real_model":
        outcome, reason = "fixture", "Engineering fixtures validate machinery, not model quality."
    elif rule is None or rule.schema_version != "nrly-inference/2":
        outcome, reason = "legacy", "Earlier inference policy; requires a new versioned assessment."
    else:
        pairs = report.inference
        expected = {"baseline", "no_op", *("control:" + x for x in record.controls)}
        # Verdict comparator names are stored as kind:name; inference names are comparator:name.
        expected.update("comparator:" + x.split(":", 1)[-1] for x in record.comparators)
        actual = {p.reference for p in pairs}
        complete = (
            len(actual) == len(pairs) and actual == expected
            and len(expected) == 2 + len(record.controls) + len(record.comparators)
            and len(set(record.seeds)) == len(record.seeds)
        )
        confidence = 1 - rule.alpha / (2 * len(expected))
        coherent = complete and all(
            effect.method == "case_empirical_bernstein/1"
            and effect.case_variance is not None
            and effect.cases == count
            and effect.seeds == len(record.seeds)
            and effect.cases >= 2
            and math.isclose(effect.confidence, confidence, rel_tol=0, abs_tol=1e-12)
            and all(
                math.isclose(actual_bound, expected_bound, rel_tol=0, abs_tol=1e-12)
                for actual_bound, expected_bound in zip(
                    (effect.ci_low, effect.ci_high),
                    bounded_mean_interval(
                        effect.mean_difference,
                        effect.case_variance,
                        effect.cases,
                        alpha=rule.alpha / (2 * len(expected)),
                    ),
                    strict=True,
                )
            )
            for pair in pairs
            for effect, count in (
                (pair.target, record.holdout.targets),
                (pair.regression, record.holdout.regressions),
            )
        )
        if not coherent:
            outcome, reason = (
                "incomplete",
                "Missing references or incompatible statistical evidence.",
            )
        else:
            base = next(p for p in pairs if p.reference == "baseline")
            if base.target.ci_high < 0 or base.regression.ci_high < -rule.regression_margin:
                outcome, reason = (
                    "harmful",
                    "Evidence of harm against the original under this protocol.",
                )
            elif any(p.target.ci_high < 0 for p in pairs):
                outcome, reason = (
                    "contradicted",
                    "A registered alternative outperformed the candidate.",
                )
            elif (
                record.controls
                and not report.issues
                and all(p.target.ci_low > 0 for p in pairs)
                and base.regression.ci_low >= -rule.regression_margin
            ):
                outcome, reason = (
                    "supported",
                    "Targets improved over every reference within the regression tolerance.",
                )
    return EvidenceAssessment(
        evidence_digest=digest(record),
        study_id=record.study_id,
        context=record.comparison_context,
        holdout_digest=record.holdout.digest,
        runtime_fingerprint=record.runtime_fingerprint,
        outcome=outcome,
        reason=reason,
    )


def assess_lever(entry: LeverEntry) -> LeverAssessment:
    entry = LeverEntry.model_validate(entry.model_dump())
    records = tuple(
        assess_evidence(r) for r in (entry.verdict, *entry.replications) if r is not None
    )
    outcomes = {r.outcome for r in records}
    supported = "supported" in outcomes
    negative = bool(outcomes & {"harmful", "contradicted"})
    if supported and negative:
        standing: Standing = "contested"
        reason = "Support and adverse evidence coexist; inspect the protocols before use."
    elif "harmful" in outcomes:
        standing, reason = "harmful", "At least one current-policy study found harm."
    elif "contradicted" in outcomes:
        standing, reason = "contradicted", "Evidence against the improvement claim is recorded."
    elif supported:
        standing, reason = (
            "supported",
            "Supported within recorded protocols; not a universal claim.",
        )
    elif records:
        standing, reason = (
            "inconclusive",
            "The current policy does not establish support or refutation.",
        )
    else:
        standing, reason = "unassessed", "No held-out assessment is recorded."
    # An unsuccessful repeat does not refute a stronger study. It does qualify its scope.
    if supported and not negative and any(r.outcome != "supported" for r in records):
        reason += " Some recorded studies remain inconclusive, incomplete, or legacy."
    contexts = {r.context for r in records if r.context is not None}
    if len(contexts) > 1 or any(r.context is None for r in records):
        reason += " Protocols differ or their comparability is unrecorded; results are not pooled."
    actions: dict[Standing, UsageAction] = {
        "supported": "shadow_evaluation_only",
        "contested": "resolve_conflict",
        "harmful": "retain_original",
        "contradicted": "retain_original",
        "unassessed": "continue_research",
        "inconclusive": "continue_research",
    }
    action = actions[standing]
    usage = UsageDecision(
        action=action,
        reason={
            "continue_research": "Continue investigation; retain the original for operational use.",
            "shadow_evaluation_only": (
                "Eligible for a separate shadow evaluation, not automatic adoption."
            ),
            "resolve_conflict": "Retain the original while investigating conflicting evidence.",
            "retain_original": "Retain the original; adverse evidence requires investigation.",
        }[action],
    )
    # Same commitment is one evidence group even across multiple runtimes. No vote counting.
    groups = {(r.context, r.holdout_digest) for r in records}
    content = _AssessmentContent(
        entry_id=entry.id,
        standing=standing,
        reason=reason,
        evidence=records,
        usage=usage,
        evidence_groups=len(groups),
    )
    return LeverAssessment(id=digest(content), **content.model_dump())


def export_assessment(directory: Path, entry: LeverEntry) -> LeverAssessment:
    assessment = assess_lever(entry)
    write_immutable(directory, "assessment.json", canonical_json(assessment).encode())
    return assessment


def read_assessment(directory: Path, entry: LeverEntry) -> LeverAssessment:
    saved = LeverAssessment.model_validate_json(
        read_local_file(directory, "assessment.json", MAX_MANIFEST_BYTES),
    )
    if saved != assess_lever(entry):
        raise NrlyError("assessment_mismatch", "assessment does not match its evidence and policy")
    return saved
