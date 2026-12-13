"""Read-only discovery sensitivity analysis over a saved development dial."""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Literal

from pydantic import Field, ValidationError

from nrly.contracts import Contract, NrlyError, digest
from nrly.discovery import select_candidate
from nrly.lever_contracts import Dial, DiscoveryRule, DiscoverySelection, StrengthWindow
from nrly.study_contracts import EffectEstimate

RejectionReason = Literal["missing_measurement", "below_target_gain", "too_many_new_failures"]
ScenarioName = Literal["recorded", "zero_losses", "higher_gain", "one_more_loss", "lower_gain"]


class TradeoffPoint(Contract):
    """One requested strength. Missing measurements have no inferred scores."""

    strength: float = Field(ge=-16, le=16)
    measured: bool
    target_gain: float | None = Field(ge=-1, le=1)
    worst_seed_gain: float | None = Field(ge=-1, le=1)
    newly_broken_cases: int | None = Field(ge=0, le=10000)
    new_failure_rate: float | None = Field(ge=0, le=1)
    eligible: bool
    on_frontier: bool
    reasons: list[RejectionReason] = Field(max_length=2)


class SensitivityScenario(Contract):
    name: ScenarioName
    selection: DiscoverySelection
    window: StrengthWindow | None


class DialExploration(Contract):
    """Observed tradeoffs on saved development cases. No new execution or confirmation."""

    schema_version: Literal["nrly-dial-exploration/1"] = "nrly-dial-exploration/1"
    evidence: Literal["exploratory_development"] = "exploratory_development"
    dial_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    cases: int = Field(ge=2, le=10000)
    seeds: list[int] = Field(min_length=1, max_length=32)
    regression_cases: int = Field(ge=1, le=10000)
    recorded_nomination: float | None = Field(ge=-16, le=16)
    recorded_selection: DiscoverySelection
    selection: DiscoverySelection
    window: StrengthWindow | None
    points: list[TradeoffPoint] = Field(min_length=1, max_length=32)
    frontier_strengths: list[float] = Field(min_length=1, max_length=32)
    scenarios: list[SensitivityScenario] = Field(max_length=5)


def _count(rate: float, total: int) -> int:
    # Rates are means across the same cases and seeds. Different summation orders
    # may differ by a few ulps, but a pass must still represent a whole execution.
    count = round(rate * total)
    if not math.isclose(rate, count / total, rel_tol=0, abs_tol=1e-12):
        raise NrlyError("invalid_dial", "a recorded rate is inconsistent with its case count")
    return count


def _net_passes(effect: EffectEstimate) -> int:
    """Each case with a net change gained or lost between one and all seeds."""
    gained = _count(effect.mean_difference, effect.seeds * effect.cases)
    minimum = effect.improved_cases - effect.seeds * effect.regressed_cases
    maximum = effect.seeds * effect.improved_cases - effect.regressed_cases
    if not minimum <= gained <= maximum:
        raise NrlyError("invalid_dial", "the net change conflicts with paired case counts")
    return gained


def _observations(dial: Dial, regressions: int) -> dict[float, tuple[int, int]]:
    """Check the aggregates used for selection and return comparable integer counts."""
    seeds = len(dial.seeds)
    targets = dial.cases - regressions
    if (
        not 1 <= targets < dial.cases <= 10000
        or len(set(dial.seeds)) != seeds
        or any(not 0 <= seed < 2**32 for seed in dial.seeds)
    ):
        raise NrlyError("invalid_dial", "the recorded case or seed layout is invalid")
    original_targets = _count(dial.baseline_target_rate, seeds * targets)
    original_regressions = _count(dial.baseline_regression_rate, seeds * regressions)
    counts = {}
    for point in dial.points:
        metrics = point.discovery
        target, regression = point.inference.target, point.inference.regression
        if (
            metrics is None
            or point.inference.reference != "baseline"
            or target.cases != targets
            or regression.cases != regressions
            or metrics.regression_cases != regressions
            or target.seeds != seeds
            or regression.seeds != seeds
            or len(metrics.target_seed_effects) != seeds
        ):
            raise NrlyError("invalid_dial", "all strengths must cover the same cases and seeds")
        gained = _net_passes(target)
        change = _net_passes(regression)
        effects = [_count(effect, targets) for effect in metrics.target_seed_effects]
        passed = _count(point.regression_rate, seeds * regressions)
        broken = metrics.newly_broken_cases
        if (
            gained != _count(point.target_rate, seeds * targets) - original_targets
            or gained != sum(effects)
            or sum(max(0, -x) for x in effects) > original_targets
            or sum(max(0, x) for x in effects) > seeds * targets - original_targets
            or change != passed - original_regressions
            or broken < regression.regressed_cases
            or broken > min(original_regressions, seeds * regressions - passed)
            or -change > seeds * broken
            or (seeds == 1 and broken != regression.regressed_cases)
        ):
            raise NrlyError("invalid_dial", "recorded gains or newly broken cases disagree")
        counts[point.strength] = (gained, broken)
    return counts


def _frontier(counts: dict[float, tuple[int, int]]) -> list[float]:
    # Equal observations tie. Neither the edit size nor adjacency enters this
    # descriptive two-objective comparison, both still matter to the selector.
    return [
        strength
        for strength, (gain, broken) in counts.items()
        if not any(
            other_gain >= gain
            and other_broken <= broken
            and (other_gain > gain or other_broken < broken)
            for other_gain, other_broken in counts.values()
        )
    ]


def _reasons(gain: float | None, rate: float | None, rule: DiscoveryRule) -> list[RejectionReason]:
    if gain is None or rate is None:
        return ["missing_measurement"]
    reasons: list[RejectionReason] = []
    if gain < rule.minimum_target_gain:
        reasons.append("below_target_gain")
    if rate > rule.maximum_new_failure_rate:
        reasons.append("too_many_new_failures")
    return reasons


def reasons_for(point: TradeoffPoint, rule: DiscoveryRule) -> list[RejectionReason]:
    """Explain any failed thresholds for this point under an alternate rule."""
    return _reasons(point.target_gain, point.new_failure_rate, rule)


def max_broken_cases(rule: DiscoveryRule, cases: int) -> int:
    """Largest whole count admitted by the same fraction comparison as discovery."""
    if not 1 <= cases <= 10000:
        raise NrlyError("invalid_dial", "expected 1 to 10000 regression cases")
    # floor(cap * n) is one too low for limits such as 29% of 100 due to rounding.
    return (
        bisect_right(range(cases + 1), rule.maximum_new_failure_rate, key=lambda n: n / cases) - 1
    )


def _tradeoffs(
    dial: Dial, selection: DiscoverySelection, frontier: list[float]
) -> list[TradeoffPoint]:
    points = {point.strength: point for point in dial.points}
    result = []
    for strength in selection.requested_strengths:
        point = points.get(strength)
        metrics = point.discovery if point else None
        gain = point.inference.target.mean_difference if point else None
        rate = metrics.newly_broken_cases / metrics.regression_cases if metrics else None
        result.append(
            TradeoffPoint(
                strength=strength,
                measured=point is not None,
                target_gain=gain,
                worst_seed_gain=min(metrics.target_seed_effects) if metrics else None,
                newly_broken_cases=metrics.newly_broken_cases if metrics else None,
                new_failure_rate=rate,
                eligible=strength in selection.eligible_strengths,
                on_frontier=strength in frontier,
                reasons=_reasons(gain, rate, selection.rule),
            )
        )
    return result


def _scenarios(
    dial: Dial, recorded: DiscoverySelection, selection: DiscoverySelection, regressions: int
) -> list[SensitivityScenario]:
    rule = selection.rule
    gain = rule.minimum_target_gain
    cap = rule.maximum_new_failure_rate
    result: list[SensitivityScenario] = []

    def scenario(name: ScenarioName, candidate: DiscoveryRule) -> SensitivityScenario:
        suggestion, region = select_candidate(
            dial.points,
            candidate,
            recorded.requested_strengths,
            sampled=dial.generation.temperature > 0,
        )
        return SensitivityScenario(name=name, selection=suggestion, window=region)

    def add(item: SensitivityScenario) -> None:
        if item.selection.rule != rule and all(
            alt.selection.rule != item.selection.rule for alt in result
        ):
            result.append(item)

    add(scenario("recorded", recorded.rule))
    # Prefer the first stricter tier that changes the decision. These are post-hoc
    # questions about the same data, never an adjustment to the recorded threshold.
    higher = None
    for tier in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        if tier <= gain:
            continue
        trial = scenario(
            "higher_gain", DiscoveryRule(minimum_target_gain=tier, maximum_new_failure_rate=cap)
        )
        higher = higher or trial
        if (
            trial.selection.suggested_strength != selection.suggested_strength
            or trial.selection.next_step != selection.next_step
        ):
            higher = trial
            break
    if higher is not None:
        add(higher)
    add(
        scenario("zero_losses", DiscoveryRule(minimum_target_gain=gain, maximum_new_failure_rate=0))
    )
    next_loss = max_broken_cases(rule, regressions) + 1
    if next_loss <= regressions:
        add(
            scenario(
                "one_more_loss",
                DiscoveryRule(
                    minimum_target_gain=gain,
                    maximum_new_failure_rate=next_loss / regressions,
                ),
            )
        )
    lower = max(
        (
            p.inference.target.mean_difference
            for p in dial.points
            if 0 < p.inference.target.mean_difference < gain
        ),
        default=None,
    )
    if lower is not None:
        add(
            scenario(
                "lower_gain",
                DiscoveryRule(
                    minimum_target_gain=lower,
                    maximum_new_failure_rate=cap,
                ),
            )
        )
    return result


def explore_dial(dial: Dial, rule: DiscoveryRule | None = None) -> DialExploration:
    """Reselect a development candidate without modifying the dial or its nomination."""
    # Frozen contracts can still contain mutable lists. Validate fresh values at
    # this boundary and keep the result independent of the caller's input.
    try:
        dial = Dial.model_validate(dial.model_dump(), strict=True)
        if rule is not None:
            rule = DiscoveryRule.model_validate(rule.model_dump(), strict=True)
    except ValidationError as error:
        raise NrlyError("invalid_dial", "invalid dial or discovery thresholds") from error
    saved = dial.discovery
    if saved is None:
        raise NrlyError(
            "discovery_unavailable",
            "this dial lacks per-seed discovery metrics. Run a new development dial to explore it",
        )
    requested = saved.requested_strengths
    if any(s == 0 or not -16 <= s <= 16 for s in requested):
        raise NrlyError("invalid_dial", "requested strengths must be nonzero and within [-16, 16]")
    regressions = dial.points[0].inference.regression.cases
    frontier = _frontier(_observations(dial, regressions))
    sampled = dial.generation.temperature > 0
    recorded, original_window = select_candidate(
        dial.points, saved.rule, requested, sampled=sampled
    )
    if (
        recorded.suggested_strength != saved.suggested_strength
        or recorded.eligible_strengths != saved.eligible_strengths
        or recorded.next_step != saved.next_step
        or original_window != dial.window
    ):
        raise NrlyError("invalid_dial", "the recorded discovery decision cannot be reproduced")
    selection, window = select_candidate(
        dial.points, rule or saved.rule, requested, sampled=sampled
    )
    return DialExploration(
        dial_digest=digest(dial),
        cases=dial.cases,
        seeds=dial.seeds,
        regression_cases=regressions,
        recorded_nomination=dial.nominated,
        recorded_selection=recorded,
        selection=selection,
        window=window,
        points=_tradeoffs(dial, selection, frontier),
        frontier_strengths=frontier,
        scenarios=_scenarios(dial, recorded, selection, regressions),
    )
