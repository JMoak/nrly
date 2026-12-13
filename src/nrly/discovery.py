"""Development selection. No p-values, confidence claims, or automatic confirmation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

from nrly.lever_contracts import (
    DiscoveryMetrics,
    DiscoveryRule,
    DiscoverySelection,
    DosePoint,
    StrengthWindow,
)


class SelectionPoint(NamedTuple):
    """Only the observations needed to choose a development candidate."""

    strength: float
    gain: float
    discovery: DiscoveryMetrics | None


def select_candidate(
    points: Sequence[DosePoint],
    rule: DiscoveryRule,
    requested_strengths: Sequence[float],
    *,
    sampled: bool,
) -> tuple[DiscoverySelection, StrengthWindow | None]:
    """Prefer adjacent eligible measurements; missing points and zero break a region."""
    return select_observations(
        [
            SelectionPoint(p.strength, p.inference.target.mean_difference, p.discovery)
            for p in points
        ],
        rule,
        requested_strengths,
        sampled=sampled,
    )


def select_observations(
    points: Sequence[SelectionPoint],
    rule: DiscoveryRule,
    requested_strengths: Sequence[float],
    *,
    sampled: bool,
) -> tuple[DiscoverySelection, StrengthWindow | None]:
    """Shared selection for both measured dials and case sensitivity calculations."""
    measured = {point.strength: point for point in points}
    runs: list[list[SelectionPoint]] = []
    previous: float | None = None
    adjacent = False
    helped = False
    for strength in sorted(set(requested_strengths)):
        point = measured.get(strength)
        metrics = point.discovery if point else None
        gains = point is not None and point.gain >= rule.minimum_target_gain
        helped = helped or gains
        eligible = bool(
            gains
            and metrics is not None
            and metrics.newly_broken_cases / metrics.regression_cases
            <= rule.maximum_new_failure_rate
        )
        if eligible and point is not None:
            if adjacent and previous is not None and previous * strength > 0:
                runs[-1].append(point)
            else:
                runs.append([point])
        adjacent = eligible
        previous = strength
    eligible_strengths = [point.strength for run in runs for point in run]
    if not runs:
        return DiscoverySelection(
            rule=rule,
            requested_strengths=sorted(set(requested_strengths)),
            suggested_strength=None,
            eligible_strengths=[],
            reason=(
                "Target gains came with too many newly broken regression cases."
                if helped
                else "No measured strength reached the requested observed target gain."
            ),
            next_step="review_regressions" if helped else "revise_direction",
            next_step_reason=(
                "Inspect the newly broken cases and try a smaller or different edit."
                if helped
                else "Revisit the direction or development cases before confirmation."
            ),
        ), None

    def rank(point: SelectionPoint) -> tuple[float, float, float, float]:
        assert point.discovery is not None
        return (
            min(point.discovery.target_seed_effects),
            point.gain,
            -abs(point.strength),
            -point.strength,
        )

    best = max(runs, key=lambda run: (len(run), max(rank(point) for point in run)))
    chosen = max(best, key=rank)
    assert chosen.discovery is not None
    effects = chosen.discovery.target_seed_effects
    next_step: Literal["repeat_seeds", "test_neighboring_strengths", "plan_confirmation"]
    if (sampled and len(effects) < 2) or min(effects) <= 0:
        next_step = "repeat_seeds"
        explanation = (
            "Only one seed was measured; check sensitivity to additional seeds."
            if len(effects) < 2
            else "The target gain did not repeat in every seed; investigate that variation."
        )
    elif len(best) == 1:
        next_step = "test_neighboring_strengths"
        explanation = "Only one nearby tested strength met the observed limits; test its neighbors."
    else:
        next_step = "plan_confirmation"
        explanation = "Freeze this candidate and review the cost of a fresh held-out confirmation."
    selection = DiscoverySelection(
        rule=rule,
        requested_strengths=sorted(set(requested_strengths)),
        suggested_strength=chosen.strength,
        eligible_strengths=eligible_strengths,
        reason=(
            f"Suggested from {len(best)} adjacent eligible strength(s), favoring the best "
            "worst-seed gain, then mean gain, then the smaller edit. This is development "
            "evidence; confirmation has not been established."
        ),
        next_step=next_step,
        next_step_reason=explanation,
    )
    return selection, StrengthWindow(low=best[0].strength, high=best[-1].strength, points=len(best))
