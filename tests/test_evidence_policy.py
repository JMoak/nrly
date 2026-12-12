"""Adversarial policy tests. Synthetic evidence tests inference, never model quality."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_levers import _dialled, _ops, _verdict
from test_referee import arms, candidate_repairs, study

from nrly.cli import execute, parser
from nrly.contracts import NrlyError, canonical_json
from nrly.evaluation.statistics import empirical_bernstein_interval, paired_inference
from nrly.evaluation.study_reports import assess_study_arms
from nrly.lever_assessment import assess_evidence, assess_lever, export_assessment, read_assessment
from nrly.lever_contracts import RefereeVerdict
from nrly.lever_report import render_lever
from nrly.levers import LeverMap
from nrly.study_contracts import HoldoutCommitment, InferenceRule, StudyAssessment


def evidence(
    target: float = 0.25,
    regression: float = 0,
    *,
    n: int = 2048,
    context: str = "a" * 64,
    runtime: str = "b" * 64,
) -> RefereeVerdict:
    rule = InferenceRule()
    references = ["baseline", "no_op", "control:random-direction", "comparator:be-brief"]

    def differences(rate: float) -> list[int]:
        changed = round(abs(rate) * n)
        return [1 if rate > 0 else -1] * changed + [0] * (n - changed)

    pairs = [
        paired_inference(
            name, [differences(target)] * 2, [differences(regression)] * 2,
            rule, comparisons=len(references),
        )
        for name in references
    ]
    original = _verdict(_ops())
    return RefereeVerdict.model_validate(
        {
            **original.model_dump(),
            "inference_rule": rule,
            "holdout": HoldoutCommitment(digest="7" * 64, count=n * 2, targets=n, regressions=n),
            "comparison_context": context,
            "runtime_fingerprint": runtime,
            # Deliberately misleading historical flags: current assessment must use the bounds.
            "assessment": StudyAssessment(
                scope="real_model",
                verdict="observed_improvement",
                recommendation="candidate_supported",
                inference=pairs,
            ),
        }
    )


@pytest.mark.parametrize("n", [8, 64, 2048])
def test_zero_observed_regressions_never_prove_zero_tolerance(n: int) -> None:
    result = paired_inference("baseline", [[1] * n], [[0] * n], InferenceRule(regression_margin=0))
    assert result.regression.ci_low < 0 < result.regression.ci_high
    assert not result.regression_non_inferior


def test_power_sample_size_and_seed_repeats_are_honest() -> None:
    small = evidence(n=8)
    assert assess_evidence(small).outcome == "inconclusive"
    assert assess_evidence(evidence()).outcome == "supported"
    assert assess_evidence(evidence(target=-0.25)).outcome == "harmful"
    assert assess_evidence(evidence(regression=-0.25)).outcome == "harmful"
    assert assess_evidence(evidence(target=0)).outcome == "inconclusive"
    rule = InferenceRule()
    one = paired_inference("baseline", [[1, 0] * 32], [[0] * 64], rule)
    repeated = paired_inference("baseline", [[1, 0] * 32] * 32, [[0] * 64] * 32, rule)
    assert one.target.ci_low == repeated.target.ci_low
    assert one.regression.ci_low == repeated.regression.ci_low
    multiple = paired_inference("baseline", [[1, 0] * 32], [[0] * 64], rule, comparisons=18)
    assert multiple.target.ci_low < one.target.ci_low


@pytest.mark.parametrize("values", [[], [0], [float("nan"), 0], [-2, 2]])
def test_invalid_bounded_samples_are_rejected(values: list[float]) -> None:
    with pytest.raises(NrlyError):
        empirical_bernstein_interval(values, alpha=0.05)
    with pytest.raises(NrlyError):
        paired_inference("baseline", [[2, 2], [-2, -2]], [[0, 0]], InferenceRule())


@pytest.mark.parametrize("n", [8, 64, 256])
def test_exact_binomial_coverage_including_rare_unseen_losses(n: int) -> None:
    # Enumerate every possible sample count, not a Monte Carlo approximation.
    intervals = [
        empirical_bernstein_interval([-1] * k + [1] * (n - k), alpha=0.05) for k in range(n + 1)
    ]
    for p in (0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999):
        truth = 1 - 2 * p
        missed = math.fsum(
            math.comb(n, k) * p**k * (1 - p) ** (n - k)
            for k, (low, high) in enumerate(intervals)
            if not low <= truth <= high
        )
        assert missed <= 0.05 + 1e-12


def test_actual_scoring_pipeline_uses_family_size() -> None:
    spec = study(targets=256, regressions=2048, inference={}, run_budget={"max_cases": 2304})
    report = assess_study_arms(spec, arms(spec, candidate_repairs(spec)))
    assert report.verdict == "observed_improvement"
    assert {p.reference for p in report.inference} == {"baseline", "no_op"}
    for pair in report.inference:
        assert pair.regression.confidence == 1 - 0.05 / 4
        assert pair.regression.ci_low < 0
        assert pair.target.method == "case_empirical_bernstein/1"


def test_contrary_replication_changes_standing_without_rewriting_history(tmp_path: Path) -> None:
    store = LeverMap(tmp_path)
    root = _dialled(store)
    first = store.attach_verdict(root.id, evidence())
    original = canonical_json(first)
    assert assess_lever(first).standing == "supported"
    second = store.add_replication(first.id, evidence(target=-0.25, runtime="c" * 64))
    assessment = assess_lever(second)
    assert second.status == first.status == "inked"  # immutable historical mark
    assert assessment.standing == "contested"
    assert assessment.usage.action == "resolve_conflict"
    assert not assessment.usage.promotion_authorized
    assert assessment.evidence_groups == 1  # same protocol and holdout, different host
    assert canonical_json(store.get(first.id)) == original
    page = render_lever(second)
    assert "<b>Contested</b>" in page and 'class="sheet pencil"' in page
    assert "Historical mark: <b>inked</b>" in page
    assert "different runtime" in page and "independent replication" not in page


def test_inconclusive_repeat_qualifies_support_without_refuting_it(tmp_path: Path) -> None:
    store = LeverMap(tmp_path)
    first = store.attach_verdict(_dialled(store).id, evidence())
    repeat = evidence(target=0, runtime="c" * 64, context="d" * 64)
    entry = store.add_replication(first.id, repeat)
    result = assess_lever(entry)
    assert result.standing == "supported"
    assert "inconclusive" in result.reason and "not pooled" in result.reason
    assert result.usage.action == "shadow_evaluation_only"
    assert result.evidence_groups == 2


def test_legacy_bytes_stay_stable_and_legacy_ink_is_not_current_support(tmp_path: Path) -> None:
    store = LeverMap(tmp_path)
    entry = store.attach_verdict(_dialled(store).id, _verdict(_ops()))
    raw = canonical_json(entry)
    assert "comparison_context" not in raw and "case_variance" not in raw
    result = assess_lever(entry)
    assert result.standing == "inconclusive" and result.evidence[0].outcome == "legacy"
    assert canonical_json(entry) == raw
    assert "<b>Inconclusive</b>" in render_lever(entry)
    assert "not current-policy support" in render_lever(entry)


def test_assessment_checks_bounds_and_registered_references_not_flags() -> None:
    good = evidence()
    raw = good.model_dump()
    raw["assessment"]["inference"][0]["target"]["ci_low"] = 0.24
    assert assess_evidence(RefereeVerdict.model_validate(raw)).outcome == "incomplete"
    raw = good.model_dump()
    raw["assessment"]["inference"].pop()
    assert assess_evidence(RefereeVerdict.model_validate(raw)).outcome == "incomplete"
    raw = good.model_dump()
    for pair in raw["assessment"]["inference"]:
        pair["target_superior"] = False
        pair["regression_non_inferior"] = False
    assert assess_evidence(RefereeVerdict.model_validate(raw)).outcome == "supported"
    raw["final_error_code"] = "worker_lost"
    assert assess_evidence(RefereeVerdict.model_validate(raw)).outcome == "incomplete"


def test_better_alternative_is_distinct_from_harm_against_original(tmp_path: Path) -> None:
    good = evidence()
    raw = good.model_dump()
    alternative = evidence(target=-0.25).assessment.inference[-1]
    raw["assessment"]["inference"][-1] = alternative.model_dump()
    contrary = RefereeVerdict.model_validate(raw)
    assert assess_evidence(contrary).outcome == "contradicted"
    store = LeverMap(tmp_path)
    root = _dialled(store)
    assert assess_lever(root).standing == "unassessed"
    entry = store.attach_verdict(root.id, contrary)
    assert assess_lever(entry).standing == "contradicted"
    assert '<b>Contradicted</b>' in render_lever(entry)
    harmful = store.attach_verdict(root.id, evidence(regression=-0.25))
    assert assess_lever(harmful).standing == "harmful"
    assert '<b>Harmful</b>' in render_lever(harmful)
    assert 'class="sheet struck"' in render_lever(harmful)


@pytest.mark.parametrize("field", ["controls", "comparators", "seeds"])
def test_duplicate_design_identifiers_cannot_shrink_the_family(field: str) -> None:
    raw = evidence().model_dump()
    raw[field].append(raw[field][0])
    assert assess_evidence(RefereeVerdict.model_validate(raw)).outcome == "incomplete"


def test_issues_and_fixtures_cannot_be_current_support() -> None:
    raw = evidence().model_dump()
    raw["assessment"]["issues"] = ["an execution comparison was incomplete"]
    assert assess_evidence(RefereeVerdict.model_validate(raw)).outcome == "inconclusive"
    raw["assessment"]["scope"] = "engineering_fixture"
    assert assess_evidence(RefereeVerdict.model_validate(raw)).outcome == "fixture"


def test_export_is_immutable_bound_to_entry_and_policy(tmp_path: Path) -> None:
    store = LeverMap(tmp_path / "store")
    entry = store.attach_verdict(_dialled(store).id, evidence())
    destination = tmp_path / "assessment"
    saved = export_assessment(destination, entry)
    assert read_assessment(destination, entry) == saved
    assert export_assessment(destination, entry) == saved  # idempotent
    data = json.loads((destination / "assessment.json").read_text())
    data["standing"] = "harmful"
    (destination / "assessment.json").write_text(json.dumps(data))
    with pytest.raises(ValidationError, match="identity"):
        read_assessment(destination, entry)


def test_assess_cli_exports_the_same_validated_view(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    from nrly.lever_app import lever_map

    store = lever_map(tmp_path / "root")
    entry = store.attach_verdict(_dialled(store).id, evidence())
    assert (
        execute(
            parser().parse_args(
                [
                    "--root",
                    str(tmp_path / "root"),
                    "lever",
                    "assess",
                    entry.id,
                    "--export",
                    str(tmp_path / "out"),
                ]
            )
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["id"] == assess_lever(entry).id
    assert result["standing"] == "supported"
    assert (
        execute(
            parser().parse_args(
                ["--root", str(tmp_path / "root"), "lever", "list", "--standing", "supported"]
            )
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)[0]["standing"] == "supported"
