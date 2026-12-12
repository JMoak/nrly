"""The development loop must be useful without making confirmation claims."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_lever_app import BUDGET, DEVELOPMENT, HOLDOUT, _dial_request, _pencilled
from test_levers import BASELINE, BREAKS, FLAT, HELPS, HELPS_LESS, RUNTIME, _report

from nrly.cli import execute, parser
from nrly.contracts import GenerationSpec, ModelSpec, canonical_json
from nrly.evaluation.reports import EvaluationReport
from nrly.lever_app import DialRequest, RefereeRequest, dial_lever, lever_map, nominate_lever
from nrly.lever_assessment import assess_lever
from nrly.lever_contracts import DiscoveryRule, LeverEntry
from nrly.lever_planning import plan_dial, plan_referee
from nrly.lever_report import render_lever
from nrly.levers import build_dial
from nrly.study_contracts import InferenceRule


def measure(
    points: dict[float, list[EvaluationReport]],
    *,
    baseline: list[EvaluationReport] | None = None,
    requested: list[float] | None = None,
    sampled: bool = False,
    rule: DiscoveryRule | None = None,
):
    originals = baseline or [BASELINE]
    return build_dial(
        rule=InferenceRule(),
        truncation="unscored",
        generation=GenerationSpec(temperature=0.7 if sampled else 0),
        seeds=list(range(len(originals))),
        runtime_fingerprint=RUNTIME,
        baseline=originals,
        points={s: ("a" * 64, reports) for s, reports in points.items()},
        discovery=rule or DiscoveryRule(),
        requested_strengths=requested,
    )


def test_small_useful_dial_suggests_a_candidate_without_claiming_significance() -> None:
    dial = measure({0.5: [HELPS_LESS], 1.0: [HELPS], 2.0: [BREAKS]})
    assert dial.nominated == 1.0
    assert dial.window is not None and dial.window.points == 2
    assert dial.discovery is not None
    assert dial.discovery.eligible_strengths == [0.5, 1.0]
    assert dial.discovery.next_step == "plan_confirmation"
    assert all(not p.inference.target_superior for p in dial.points)
    assert all(not p.inference.regression_non_inferior for p in dial.points)
    assert "development evidence" in dial.discovery.reason


def test_net_zero_regression_change_does_not_hide_newly_broken_cases() -> None:
    original = _report([0] * 8, [1] * 4 + [0] * 4)
    offsetting = _report([1] * 8, [0] * 4 + [1] * 4)
    dial = measure({1.0: [offsetting]}, baseline=[original])
    assert dial.points[0].inference.regression.mean_difference == 0
    assert dial.points[0].discovery.newly_broken_cases == 4
    assert dial.nominated is None and dial.discovery.next_step == "review_regressions"


def test_a_loss_in_one_seed_cannot_be_hidden_by_seed_averaging() -> None:
    original = _report([0] * 8, [1] + [0] * 7)
    loses = _report([1] * 8, [0] * 8)
    gains = _report([1] * 8, [1, 1] + [0] * 6)
    dial = measure({1.0: [loses, gains]}, baseline=[original, original], sampled=True)
    assert dial.points[0].inference.regression.mean_difference == 0
    assert dial.points[0].discovery.newly_broken_cases == 1
    assert dial.nominated is None


def test_failed_strength_and_zero_break_candidate_regions() -> None:
    missing = measure({0.5: [HELPS], 1.5: [HELPS]}, requested=[0.5, 1, 1.5])
    assert (
        missing.window.points == 1 and missing.discovery.next_step == "test_neighboring_strengths"
    )
    opposite = measure({-1: [HELPS], 1: [HELPS]})
    assert opposite.window.points == 1


def test_region_and_worst_seed_take_priority_over_an_isolated_spike() -> None:
    dial = measure({0.5: [HELPS], 1.0: [FLAT], 1.5: [HELPS_LESS], 2: [HELPS_LESS]})
    assert dial.nominated == 1.5 and dial.window.points == 2
    mixed = measure(
        {0.5: [HELPS, FLAT], 1: [HELPS_LESS, HELPS_LESS]},
        baseline=[BASELINE, BASELINE],
        sampled=True,
    )
    assert mixed.nominated == 1


def test_next_step_depends_on_what_was_actually_measured() -> None:
    assert measure({1: [HELPS]}, sampled=True).discovery.next_step == "repeat_seeds"
    assert measure({1: [HELPS]}).discovery.next_step == "test_neighboring_strengths"
    assert measure({1: [FLAT]}).discovery.next_step == "revise_direction"
    below_threshold = measure({1: [HELPS_LESS]}, rule=DiscoveryRule(minimum_target_gain=1))
    assert below_threshold.nominated is None


def test_plan_has_no_execution_or_writes_and_reports_the_full_multipliers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    entry = _pencilled(tmp_path)
    request = _dial_request([0.5, 1.0]).model_copy(update={"seeds": [1, 2, 3]})
    request_file = tmp_path / "request.json"
    request_file.write_text(canonical_json(request), encoding="utf-8")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    def no_execution(*args, **kwargs):
        pytest.fail("planning must not create a runner")

    monkeypatch.setattr("nrly.lever_app.Runner", no_execution)
    result = plan_dial(tmp_path, entry.id, request)
    assert result.generation_runs == 9 and result.case_executions == 9 * len(DEVELOPMENT)
    assert result.allocated_output_token_budget == 9 * BUDGET.max_output_tokens
    assert (
        result.generation_token_ceiling == 9 * len(DEVELOPMENT) * request.generation.max_new_tokens
    )
    assert result.development_cases == len(DEVELOPMENT) and result.identity_checks == 1
    assert any("Greedy" in note for note in result.notes)
    assert (
        execute(
            parser().parse_args(
                [
                    "--root",
                    str(tmp_path),
                    "lever",
                    "dial",
                    entry.id,
                    str(request_file),
                    "--dry-run",
                ]
            )
        )
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output["stage"] == "exploration" and "cases" not in output
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_confirmation_plan_explains_precision_without_loading_or_revealing_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    entry = _pencilled(tmp_path)
    dial = measure({1: [HELPS]})
    from test_lever_app import _operation

    from nrly.lever_app import scale_operations

    operations = scale_operations([_operation([0.5, 0.5])], 1)
    from nrly.lever_contracts import operations_digest

    dial = dial.model_copy(
        update={
            "points": [
                dial.points[0].model_copy(
                    update={"operations_digest": operations_digest(operations)}
                )
            ]
        }
    )
    nominated = lever_map(tmp_path).attach_dial(entry.id, dial, operations)
    request = RefereeRequest(model=ModelSpec(), development_cases=DEVELOPMENT, run_budget=BUDGET)
    monkeypatch.setattr(
        "nrly.lever_app.Runner", lambda *a, **k: pytest.fail("unexpected execution")
    )
    preview = plan_referee(tmp_path, nominated.id, request, HOLDOUT)
    assert preview.generation_runs == 8  # baseline, no-op, control, candidate in two splits
    assert preview.case_executions == 4 * (len(DEVELOPMENT) + len(HOLDOUT))
    assert preview.regression_precision.minimum_unchanged_cases > 1000
    assert preview.regression_precision.unchanged_lower_bound == -1
    assert any("unresolved" in note for note in preview.notes)
    assert HOLDOUT[0].input not in canonical_json(preview)
    assert not {"input", "expected", "messages", "cases"} & preview.model_dump().keys()
    assert not (tmp_path / "studies").exists()
    request_file = tmp_path / "referee.json"
    request_file.write_text(canonical_json(request), encoding="utf-8")
    holdout_file = tmp_path / "holdout.json"
    holdout_file.write_text(
        json.dumps([case.model_dump(mode="json") for case in HOLDOUT]), encoding="utf-8"
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    arguments = parser().parse_args(
        [
            "--root",
            str(tmp_path),
            "lever",
            "referee",
            nominated.id,
            str(request_file),
            str(holdout_file),
            "--dry-run",
        ]
    )
    assert execute(arguments) == 0
    assert json.loads(capsys.readouterr().out)["generation_runs"] == 8
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_invalid_development_inputs_fail_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _pencilled(tmp_path)
    monkeypatch.setattr(
        "nrly.lever_app.Runner", lambda *a, **k: pytest.fail("unexpected execution")
    )
    request = _dial_request([1]).model_copy(
        update={"budget": BUDGET.model_copy(update={"max_cases": 1})}
    )
    with pytest.raises(ValidationError, match="case count"):
        dial_lever(tmp_path, entry.id, request)
    with pytest.raises(ValidationError, match="test-split"):
        DialRequest(model=ModelSpec(), cases=HOLDOUT, strengths=[1], seeds=[0])


def test_real_fixture_default_discovery_produces_a_reviewable_candidate(tmp_path: Path) -> None:
    """Actual isolated PyTorch execution, not fabricated results; never model-quality evidence."""
    entry = _pencilled(tmp_path)
    original = canonical_json(entry)
    request = DialRequest(
        model=ModelSpec(),
        cases=DEVELOPMENT,
        strengths=[0.5, 1, 2],
        seeds=[0],
        budget=BUDGET,
    )
    result = dial_lever(tmp_path, entry.id, request)
    assert result["nominated"] == 1
    assert result["discovery"]["next_step"] == "test_neighboring_strengths"
    assert result["failed"] == []
    revised = lever_map(tmp_path).get(result["entry_id"])
    assert revised.status == "pencil" and assess_lever(revised).standing == "unassessed"
    assert not revised.dial.points[1].inference.target_superior
    assert canonical_json(lever_map(tmp_path).get(entry.id)) == original
    assert LeverEntry.model_validate_json(canonical_json(revised)) == revised
    page = render_lever(revised)
    assert "Provisional candidate: strength 1" in page
    assert "Newly broken regression cases" in page
    assert "97.5%" in page  # the actual interval confidence, not nominal family alpha
    assert "No working window was found" not in page
    override = nominate_lever(tmp_path, revised.id, 2)
    overridden = lever_map(tmp_path).get(override["entry_id"])
    assert overridden.dial.nominated == 2
    assert overridden.dial.discovery.suggested_strength == 1
    assert "An operator overrode the suggestion" in render_lever(overridden)
    assert lever_map(tmp_path).get(revised.id).dial.nominated == 1
