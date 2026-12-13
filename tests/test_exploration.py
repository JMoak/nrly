"""Read-only sensitivity checks for development dials and exported observations."""

from pathlib import Path

import pytest
from test_discovery_usability import measure
from test_levers import BASELINE, BREAKS, FLAT, HELPS, HELPS_LESS, _build, _report

from nrly.contracts import NrlyError, canonical_json, digest
from nrly.exploration import DialExploration, explore_dial, reasons_for
from nrly.lever_contracts import Dial, DiscoveryRule

EXAMPLES = Path(__file__).resolve().parents[1] / "docs/validation/discovery-usability"


def test_changed_limits_explain_decision_without_replacing_operator_choice() -> None:
    dial = measure({0.5: [HELPS_LESS], 1: [BREAKS]}).model_copy(update={"nominated": 1.0})
    original = canonical_json(dial)
    result = explore_dial(dial, DiscoveryRule(minimum_target_gain=1))
    assert result.recorded_nomination == 1.0
    assert result.recorded_selection.suggested_strength == 0.5
    assert result.selection.suggested_strength is None
    assert result.selection.next_step == "review_regressions"
    assert result.points[0].reasons == ["below_target_gain"]
    assert result.points[1].reasons == ["too_many_new_failures"]
    assert result.points[1].new_failure_rate == 0.5
    assert result.frontier_strengths == [0.5, 1]
    assert result.scenarios[0].name == "recorded"
    assert result.scenarios[0].selection == dial.discovery
    assert result.dial_digest == digest(dial)
    assert DialExploration.model_validate_json(canonical_json(result)) == result
    result.seeds.append(7)
    assert canonical_json(dial) == original


def test_missing_points_are_gaps_and_rejection_reasons_can_coexist() -> None:
    weak = _report([1] + [0] * 7, [0] + [1] * 7)
    dial = measure({0.5: [HELPS], 1.5: [HELPS_LESS], 2: [weak]}, requested=[0.5, 1, 1.5, 2])
    result = explore_dial(dial, DiscoveryRule(minimum_target_gain=0.5))
    assert result.window.points == 1
    gap = result.points[1]
    assert gap.strength == 1 and not gap.measured and not gap.eligible and not gap.on_frontier
    assert gap.target_gain is gap.new_failure_rate is gap.newly_broken_cases is None
    assert gap.reasons == ["missing_measurement"]
    assert result.points[-1].reasons == ["below_target_gain", "too_many_new_failures"]
    assert result.frontier_strengths == [0.5]
    assert any(
        s.name == "lower_gain" and s.selection.rule.minimum_target_gain == 0.125
        for s in result.scenarios
    )
    for scenario in result.scenarios:
        for point in result.points:
            excluded = point.strength not in scenario.selection.eligible_strengths
            assert bool(reasons_for(point, scenario.selection.rule)) == excluded


def test_tied_pareto_points_keep_distinct_worst_seed_outcomes() -> None:
    mixed = _report([1] * 4 + [0] * 4, [1] * 8)
    result = explore_dial(
        measure(
            {0.5: [HELPS, FLAT], 1: [mixed, mixed], 2: [BREAKS, BREAKS], 3: [FLAT, FLAT]},
            baseline=[BASELINE, BASELINE],
            sampled=True,
        )
    )
    assert result.frontier_strengths == [0.5, 1, 2]
    assert result.points[0].target_gain == result.points[1].target_gain == 0.5
    assert result.points[0].worst_seed_gain == 0
    assert result.points[1].worst_seed_gain == 0.5
    assert result.selection.suggested_strength == 1


def test_seed_losses_count_even_when_another_seed_offsets_them() -> None:
    before = _report([0] * 8, [1, 0] * 4)
    loses = _report([1] * 8, [0] * 8)
    gains = _report([1] * 8, [1] * 8)
    dial = measure({1: [loses, gains]}, baseline=[before, before], sampled=True)
    point = explore_dial(dial).points[0]
    assert point.newly_broken_cases == 4
    assert point.new_failure_rate == 0.5
    assert point.reasons == ["too_many_new_failures"]


def test_rejects_impossible_seed_effects_even_if_mean_matches() -> None:
    dial = measure({1: [FLAT, FLAT]}, baseline=[BASELINE, BASELINE], sampled=True)
    # Both unedited target scores were zero. No seed could have lost a pass.
    dial.points[0].discovery.target_seed_effects[:] = [-0.125, 0.125]
    with pytest.raises(NrlyError, match="gains"):
        explore_dial(dial)


def test_limit_allows_exactly_one_more_whole_case_including_floating_point_boundary() -> None:
    baseline = _report([0] * 8, [1] * 100)
    point = _report([1] * 8, [0] * 30 + [1] * 70)
    dial = measure({1: [point]}, baseline=[baseline])
    result = explore_dial(dial, DiscoveryRule(maximum_new_failure_rate=0.29))
    extra = next(s for s in result.scenarios if s.name == "one_more_loss")
    assert result.selection.suggested_strength is None
    assert extra.selection.rule.maximum_new_failure_rate == 0.3
    assert extra.selection.suggested_strength == 1
    boundary = explore_dial(dial, DiscoveryRule(minimum_target_gain=1, maximum_new_failure_rate=1))
    assert all(s.name not in {"one_more_loss", "higher_gain"} for s in boundary.scenarios)
    rules = [boundary.selection.rule, *(s.selection.rule for s in boundary.scenarios)]
    assert len(set(rules)) == len(rules)


@pytest.mark.parametrize(
    ("example", "expected", "next_step"),
    [(2, 3.0, "test_neighboring_strengths"), (3, None, "revise_direction")],
)
def test_saved_real_development_dials_respond_differently_to_five_point_gain_floor(
    example: int, expected: float | None, next_step: str
) -> None:
    dial = Dial.model_validate_json((EXAMPLES / f"lever-qwen-{example}-dial.json").read_bytes())
    result = explore_dial(dial)
    assert result.selection == dial.discovery
    assert result.selection.suggested_strength == 3
    higher = next(s for s in result.scenarios if s.name == "higher_gain")
    assert higher.selection.rule.minimum_target_gain == 0.05
    assert higher.selection.suggested_strength == expected
    assert higher.selection.next_step == next_step
    assert "operations_digest" not in canonical_json(result)


def test_rejects_legacy_dials_instead_of_inferring_any_seed_losses() -> None:
    with pytest.raises(NrlyError) as caught:
        explore_dial(_build({1.0: HELPS}))
    assert caught.value.code == "discovery_unavailable"


@pytest.mark.parametrize(
    "change",
    [
        "seed_effect",
        "seed_count",
        "duplicate_seed",
        "wrong_cases",
        "wrong_losses",
        "wrong_direction",
        "selection",
        "region",
        "invalid_strength",
        "baseline",
    ],
)
def test_rejects_inconsistent_observations_and_recorded_selections(change: str) -> None:
    dial = measure({0.5: [HELPS_LESS], 1: [HELPS]})
    raw = dial.model_dump()
    metrics = raw["points"][0]["discovery"]
    if change == "seed_effect":
        metrics["target_seed_effects"] = [0.5]
    elif change == "seed_count":
        metrics["target_seed_effects"] *= 2
    elif change == "duplicate_seed":
        raw["seeds"] *= 2
    elif change == "wrong_cases":
        raw["cases"] += 1
    elif change == "wrong_losses":
        metrics["newly_broken_cases"] = 1
    elif change == "wrong_direction":
        raw["points"][0]["inference"]["target"].update(improved_cases=0, regressed_cases=7)
    elif change == "selection":
        raw["discovery"]["suggested_strength"] = 0.5
    elif change == "region":
        raw["window"] = None
    elif change == "invalid_strength":
        raw["discovery"]["requested_strengths"].append(17)
    elif change == "baseline":
        raw["baseline_target_rate"] = 0.01
    with pytest.raises(NrlyError) as caught:
        explore_dial(Dial.model_validate(raw))
    assert caught.value.code == "invalid_dial"
