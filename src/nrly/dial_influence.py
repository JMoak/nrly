"""Local descriptive sensitivity to each development case, with no model execution."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from nrly.contracts import Contract, NrlyError, digest
from nrly.dial_reuse import Reuse, original_request, prepare_reuse
from nrly.discovery import SelectionPoint, select_candidate, select_observations
from nrly.evaluation import EvaluationReport
from nrly.evaluation.statistics import case_means
from nrly.lever_app import DialRequest, LeverPlan, _plan, lever_map, scale_operations
from nrly.lever_contracts import (
    Dial,
    DiscoveryMetrics,
    DiscoveryRule,
    LeverEntry,
    operations_digest,
)
from nrly.levers import _blocks, build_dial

_Role = Literal["target", "regression"]
_Action = Literal[
    "plan_confirmation",
    "test_neighboring_strengths",
    "repeat_seeds",
    "review_regressions",
    "revise_direction",
]
_MAX_PREVIEW = 12
_MAX_RUN_BYTES = 64 * 1024 * 1024


class RecommendationCount(Contract):
    strength: float | None = Field(ge=-16, le=16)
    cases: int = Field(ge=1, le=10000)


class PivotalCase(Contract):
    """One-based development request position and decision when omitted."""

    position: int = Field(ge=1, le=10000)
    role: _Role
    suggested_strength: float | None = Field(ge=-16, le=16)
    next_step: _Action


class DialInfluence(Contract):
    schema_version: Literal["nrly-dial-influence/1"] = "nrly-dial-influence/1"
    evidence: Literal["exploratory_development"] = "exploratory_development"
    scope: Literal["engineering_fixture", "real_model"]
    entry_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    dial_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    rule: DiscoveryRule
    cases: int = Field(ge=4, le=10000)
    target_cases: int = Field(ge=2, le=9998)
    regression_cases: int = Field(ge=2, le=9998)
    recorded_nomination: float | None = Field(ge=-16, le=16)
    suggested_strength: float | None = Field(ge=-16, le=16)
    next_step: _Action
    strength_changes: int = Field(ge=0, le=10000)
    next_step_changes: int = Field(ge=0, le=10000)
    changed_cases: int = Field(ge=0, le=10000)
    recommendations: list[RecommendationCount] = Field(min_length=1, max_length=33)
    pivotal_cases: list[PivotalCase] = Field(max_length=_MAX_PREVIEW)
    preview_truncated: bool
    interpretation: str = (
        "Descriptive sensitivity only. Each calculation omits one development case across "
        "all seeds and arms and compares the algorithm's suggestion and next step. "
        "Positions start at 1 in the original request. Keep the full case set. "
        "These counts provide no independent confirmation."
    )


@dataclass(frozen=True)
class _Arm:
    """Paired observations for one measured strength, indexed within each role."""

    strength: float
    gain: float
    metrics: DiscoveryMetrics
    target_blocks: list[list[int]]
    net_by_seed: list[int]
    omitted_gains: list[float]
    broken: list[bool]

    def without(self, role: _Role, index: int) -> SelectionPoint:
        metrics = self.metrics
        if role == "target":
            gain = self.omitted_gains[index]
            effects = [
                (net - block[index]) / (len(block) - 1)
                for net, block in zip(self.net_by_seed, self.target_blocks, strict=True)
            ]
            losses = metrics.newly_broken_cases
            count = metrics.regression_cases
        else:
            gain = self.gain
            effects = metrics.target_seed_effects
            losses = metrics.newly_broken_cases - self.broken[index]
            count = metrics.regression_cases - 1
        return SelectionPoint(
            self.strength,
            gain,
            DiscoveryMetrics(
                target_seed_effects=effects,
                regression_cases=count,
                newly_broken_cases=losses,
            ),
        )


def _omitted_gains(blocks: list[list[int]]) -> list[float]:
    # Match paired_effect's order of operations, including rounding near ties. Each
    # case mean has at most 2 * seeds + 1 possible values. Sum once per distinct
    # value, keeping the work proportional to cases times seeds, even for large dials.
    means = case_means(blocks)
    representatives = {value: i for i, value in enumerate(means)}
    without = {
        value: math.fsum(means[:i] + means[i + 1 :]) / (len(means) - 1)
        for value, i in representatives.items()
    }
    return [without[value] for value in means]


def _arms(
    dial: Dial,
    baseline: list[EvaluationReport],
    points: dict[float, tuple[str, list[EvaluationReport]]],
) -> list[_Arm]:
    arms = []
    for point in dial.points:
        assert point.discovery is not None
        reports = points[point.strength][1]
        targets = _blocks(reports, baseline, "target")
        regressions = _blocks(reports, baseline, "regression")
        arms.append(
            _Arm(
                strength=point.strength,
                gain=point.inference.target.mean_difference,
                metrics=point.discovery,
                target_blocks=targets,
                net_by_seed=[sum(block) for block in targets],
                omitted_gains=_omitted_gains(targets),
                broken=[any(x < 0 for x in case) for case in zip(*regressions, strict=True)],
            )
        )
    return arms


def _summarize(
    entry_id: str,
    dial: Dial,
    rule: DiscoveryRule,
    baseline: list[EvaluationReport],
    points: dict[float, tuple[str, list[EvaluationReport]]],
) -> DialInfluence:
    assert dial.discovery is not None
    requested = dial.discovery.requested_strengths
    sampled = dial.generation.temperature > 0
    full, _ = select_candidate(dial.points, rule, requested, sampled=sampled)
    arms = _arms(dial, baseline, points)
    positions: Counter[_Role] = Counter()
    outcomes: Counter[float | None] = Counter()
    pivotal: list[PivotalCase] = []
    changed = strengths = actions = 0
    for position, case in enumerate(baseline[0].cases, start=1):
        index = positions[case.role]
        positions[case.role] += 1
        choice, _ = select_observations(
            [arm.without(case.role, index) for arm in arms],
            rule,
            requested,
            sampled=sampled,
        )
        outcomes[choice.suggested_strength] += 1
        strength_changed = choice.suggested_strength != full.suggested_strength
        action_changed = choice.next_step != full.next_step
        strengths += strength_changed
        actions += action_changed
        if strength_changed or action_changed:
            changed += 1
            if len(pivotal) < _MAX_PREVIEW:
                pivotal.append(
                    PivotalCase(
                        position=position,
                        role=case.role,
                        suggested_strength=choice.suggested_strength,
                        next_step=choice.next_step,
                    )
                )
    return DialInfluence(
        entry_id=entry_id,
        dial_digest=digest(dial),
        scope=baseline[0].scope,
        cases=dial.cases,
        target_cases=positions["target"],
        regression_cases=positions["regression"],
        rule=rule,
        recorded_nomination=dial.nominated,
        suggested_strength=full.suggested_strength,
        next_step=full.next_step,
        strength_changes=strengths,
        next_step_changes=actions,
        changed_cases=changed,
        recommendations=[
            RecommendationCount(strength=strength, cases=cases)
            for strength, cases in outcomes.most_common()
        ],
        pivotal_cases=pivotal,
        preview_truncated=changed > len(pivotal),
    )


def _check_limits(dial: Dial) -> None:
    if dial.discovery is None or dial.receipt_digest is None:
        raise NrlyError("reuse_unavailable", "analysis requires a local discovery dial receipt")
    runs = (len(dial.discovery.requested_strengths) + 1) * len(dial.seeds)
    if runs > 128 or runs * dial.cases > 50000:
        raise NrlyError(
            "influence_limit",
            "analysis supports up to 128 requested runs and 50000 case executions",
        )
    if (
        dial.rule.schema_version == "nrly-inference/1"
        and dial.rule.resamples * dial.cases * len(dial.points) > 8_000_000
    ):
        raise NrlyError("influence_limit", "the legacy bootstrap exceeds the verification limit")


def analyze_influence(
    root: Path, entry_id: str, rule: DiscoveryRule | None = None
) -> DialInfluence:
    """Verify local development evidence once, then recompute only descriptive decisions."""
    return analyze_rules(root, entry_id, [rule])[0]


def analyze_rules(
    root: Path,
    entry_id: str,
    rules: Sequence[DiscoveryRule | None],
) -> list[DialInfluence]:
    """Use one verification pass for all the rules displayed on an explorer page."""
    if not 1 <= len(rules) <= 6:
        raise NrlyError("influence_limit", "compare one to six discovery rules at a time")
    data = verified_development(root, entry_id)
    targets = sum(case.role == "target" for case in data.request.cases)
    if min(targets, len(data.request.cases) - targets) < 2:
        raise NrlyError("influence_unavailable", "influence needs two cases per role")
    return [
        _summarize(
            entry_id,
            data.dial,
            data.request.discovery
            if rule is None
            else DiscoveryRule.model_validate(rule.model_dump(), strict=True),
            data.baseline,
            data.points,
        )
        for rule in rules
    ]


@dataclass(frozen=True)
class Development:
    """Local-only evidence. This includes private inputs and must never be serialized."""

    entry: LeverEntry
    dial: Dial
    request: DialRequest
    plan: LeverPlan
    reuse: Reuse
    baseline: list[EvaluationReport]
    points: dict[float, tuple[str, list[EvaluationReport]]]


def verified_development(root: Path, entry_id: str, *, retain_answers: bool = False) -> Development:
    """Rebuild a bounded development dial before examining any case-level results."""
    levers = lever_map(root)
    entry = levers.get(entry_id)
    dial = entry.dial
    if dial is None:
        raise NrlyError("reuse_unavailable", "run a development dial before analysis")
    _check_limits(dial)
    request = original_request(root, entry_id)
    plan = _plan(root, levers, entry)
    reuse = prepare_reuse(
        root,
        entry,
        request,
        plan,
        collect=True,
        max_run_bytes=_MAX_RUN_BYTES,
        retain_answers=retain_answers,
    )
    baseline = [reuse.reports[None, seed] for seed in dial.seeds]
    points = {
        point.strength: (
            operations_digest(scale_operations(plan.unit_operations, point.strength)),
            [reuse.reports[point.strength, seed] for seed in dial.seeds],
        )
        for point in dial.points
    }
    # A receipt pins its inputs. The public aggregates must also match them.
    # The operator can choose another measured edit without changing observations.
    rebuilt = build_dial(
        rule=request.rule,
        truncation=request.truncation,
        generation=request.generation,
        seeds=request.seeds,
        runtime_fingerprint=reuse.identity.fingerprint,
        baseline=baseline,
        points=points,
        discovery=request.discovery,
        requested_strengths=request.strengths,
    )
    expected = rebuilt.model_copy(
        update={"nominated": dial.nominated, "receipt_digest": dial.receipt_digest}
    )
    operations = (
        scale_operations(plan.unit_operations, dial.nominated) if dial.nominated is not None else []
    )
    if expected != dial or operations != entry.operations:
        raise NrlyError(
            "reuse_mismatch", "the recorded dial differs from its verified measurements"
        )
    return Development(entry, dial, request, plan, reuse, baseline, points)
