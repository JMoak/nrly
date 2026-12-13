"""Single-case discovery sensitivity and integrity of the local evidence."""

from collections import Counter
from pathlib import Path

import pytest
from test_discovery_usability import measure
from test_lever_app import BUDGET, DEVELOPMENT, _pencilled
from test_levers import _report

from nrly.contracts import ModelSpec, NrlyError, canonical_json
from nrly.dial_influence import DialInfluence, _summarize, analyze_influence
from nrly.evaluation import EvaluationReport
from nrly.lever_app import DialRequest, dial_lever, lever_map, nominate_lever
from nrly.lever_contracts import DiscoveryRule


def _rows(targets: str, regressions: str) -> EvaluationReport:
    # Interleaved request order forces the position and the role index to differ.
    report = _report(list(map(int, targets)), list(map(int, regressions)))
    rows = [case for pair in zip(report.cases[:4], report.cases[4:], strict=True) for case in pair]
    return report.model_copy(update={"cases": rows})


def _without(report: EvaluationReport, index: int) -> EvaluationReport:
    remaining = [case for i, case in enumerate(report.cases) if i != index]
    return _report(
        [int(c.outcome == "pass") for c in remaining if c.role == "target"],
        [int(c.outcome == "pass") for c in remaining if c.role == "regression"],
    )


@pytest.mark.parametrize("gain, cap", [(0.25, 0.25), (0.5, 0.0), (0.125, 0.0)])
def test_omitting_cases_matches_brute_force_dials_across_arms_and_seeds(
    gain: float, cap: float
) -> None:
    rule = DiscoveryRule(minimum_target_gain=gain, maximum_new_failure_rate=cap)
    baseline = [_rows("0000", "1011"), _rows("0000", "0111")]
    observations = {
        0.5: [_rows("1000", "1011"), _rows("0100", "0111")],
        # A regression loss in the first seed is offset by the second seed.
        1.0: [_rows("1000", "0011"), _rows("1111", "1111")],
        2.0: [_rows("1111", "0000"), _rows("1111", "0000")],
    }
    requested = [0.5, 1.0, 1.5, 2.0]
    dial = measure(observations, baseline=baseline, sampled=True, requested=requested)
    result = _summarize(
        "b" * 64, dial, rule, baseline, {s: ("a" * 64, r) for s, r in observations.items()}
    )
    full = measure(
        observations, baseline=baseline, sampled=True, requested=requested, rule=rule
    ).discovery
    assert result.suggested_strength == full.suggested_strength
    assert result.next_step == full.next_step
    choices = [
        measure(
            {s: [_without(r, index) for r in rows] for s, rows in observations.items()},
            baseline=[_without(r, index) for r in baseline],
            sampled=True,
            requested=requested,
            rule=rule,
        ).discovery
        for index in range(dial.cases)
    ]
    assert {r.strength: r.cases for r in result.recommendations} == Counter(
        choice.suggested_strength for choice in choices
    )
    assert result.strength_changes == sum(
        choice.suggested_strength != full.suggested_strength for choice in choices
    )
    assert result.next_step_changes == sum(choice.next_step != full.next_step for choice in choices)
    expected = [
        (i + 1, baseline[0].cases[i].role, choice.suggested_strength, choice.next_step)
        for i, choice in enumerate(choices)
        if (choice.suggested_strength, choice.next_step)
        != (full.suggested_strength, full.next_step)
    ]
    assert result.changed_cases == len(expected) > 0
    assert [
        (p.position, p.role, p.suggested_strength, p.next_step) for p in result.pivotal_cases
    ] == expected
    if gain == 0.25:
        assert full.suggested_strength == 1 and choices[0].next_step == "repeat_seeds"
        assert choices[3].suggested_strength == 0.5
    elif gain == 0.5:
        assert full.suggested_strength is None and choices[1].suggested_strength == 1


def test_preview_is_bounded_even_when_many_cases_change_the_decision() -> None:
    original = [_report([0] * 32, [1, 1])]
    edit = [_report([1] * 16 + [0] * 16, [1, 1])]
    dial = measure({1: edit}, baseline=original)
    result = _summarize(
        "b" * 64, dial, DiscoveryRule(minimum_target_gain=0.5), original, {1: ("a" * 64, edit)}
    )
    assert result.changed_cases == result.strength_changes == 16
    assert result.preview_truncated
    assert [case.position for case in result.pivotal_cases] == list(range(1, 13))
    assert all(case.suggested_strength is None for case in result.pivotal_cases)


def test_two_per_role_still_supports_descriptive_omissions() -> None:
    # Each omission leaves one observation in a role, too few for inference.
    original = [_report([0, 0], [1, 1])]
    edit = [_report([1, 0], [0, 1])]
    dial = measure({1: edit}, baseline=original)
    result = _summarize(
        "b" * 64, dial, DiscoveryRule(maximum_new_failure_rate=0.5), original, {1: ("a" * 64, edit)}
    )
    assert result.suggested_strength == 1
    assert result.target_cases == result.regression_cases == 2
    assert [(case.position, case.next_step) for case in result.pivotal_cases] == [
        (1, "revise_direction"),
        (4, "review_regressions"),
    ]


@pytest.fixture(scope="module")
def local_dial(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("influence")
    entry = _pencilled(root)
    # Only one target has an answer that the tiny model repairs.
    cases = [DEVELOPMENT[6], DEVELOPMENT[0]]
    cases.extend(c.model_copy(update={"expected": "-111777"}) for c in DEVELOPMENT[1:6])
    cases.extend(DEVELOPMENT[7:])
    request = DialRequest(
        model=ModelSpec(),
        cases=cases,
        strengths=[1, 2],
        seeds=[0],
        budget=BUDGET,
    )
    result = dial_lever(root, entry.id, request)
    assert result["nominated"] == 1
    chosen = nominate_lever(root, result["entry_id"], 2)
    return root, chosen["entry_id"]


def test_local_case_positions_are_private_and_independent_of_override(
    local_dial: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, key = local_dial
    monkeypatch.setattr("nrly.lever_app.Runner", lambda *a: pytest.fail("unexpected execution"))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = analyze_influence(root, key)
    assert result.scope == "engineering_fixture"
    assert result.recorded_nomination == 2 and result.suggested_strength == 1
    assert result.changed_cases == result.strength_changes == result.next_step_changes == 1
    assert result.pivotal_cases[0].position == 2
    assert result.pivotal_cases[0].role == "target"
    assert result.pivotal_cases[0].suggested_strength is None
    assert not result.preview_truncated
    encoded = canonical_json(result)
    assert "-111777" not in encoded and DEVELOPMENT[0].input not in encoded
    assert all(c.id not in encoded for c in DEVELOPMENT)
    assert DialInfluence.model_validate_json(encoded) == result
    stricter = analyze_influence(root, key, DiscoveryRule(minimum_target_gain=0.2))
    assert stricter.suggested_strength is None and stricter.changed_cases == 5
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_resealed_dial_must_still_match_local_aggregates(local_dial: tuple[Path, str]) -> None:
    root, key = local_dial
    levers = lever_map(root)
    entry = levers.get(key)
    bad = entry.dial.model_copy(update={"baseline_target_rate": 0.25})
    changed = levers.attach_dial(key, bad, entry.operations)
    with pytest.raises(NrlyError, match="verified measurements"):
        analyze_influence(root, changed.id)


def test_influence_limits_bound_receipt_access(
    local_dial: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, key = local_dial
    monkeypatch.setattr("nrly.dial_influence._MAX_RUN_BYTES", 1)
    with pytest.raises(NrlyError) as too_large:
        analyze_influence(root, key)
    assert too_large.value.code == "budget_exceeded"
    levers = lever_map(root)
    entry = levers.get(key)
    oversized = entry.dial.model_copy(update={"cases": 10000, "seeds": [0, 1]})
    changed = levers.attach_dial(key, oversized, entry.operations)
    with pytest.raises(NrlyError) as too_many:
        analyze_influence(root, changed.id)
    assert too_many.value.code == "influence_limit"
