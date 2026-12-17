"""Search admission, decision boundaries and public summary integrity."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from nrly.cli import execute, parser
from nrly.contracts import (
    CaseSpec,
    GenerationSpec,
    ModelSpec,
    NrlyError,
    TaskAdapterSpec,
    canonical_json,
)
from nrly.evaluation import CaseEvaluation, EvaluationReport, GroupSummary
from nrly.formatting import format_choice_output
from nrly.lever_app import DialRequest
from nrly.lever_contracts import DiscoveryRule, LeverSite, RecipeSpec
from nrly.search import (
    Arm,
    SearchRequest,
    SearchResult,
    Selection,
    Strategy,
    best,
    compare,
    decide,
    plan_search,
    score_arm,
)

RULE = DiscoveryRule(minimum_target_gain=0.5, maximum_new_failure_rate=0)
EDIT = Strategy(method="edit", parameter="layer.weight", strength=1)
ORIGINAL = Strategy(method="original")
PROMPT = Strategy(method="prompt")
RANDOM = EDIT.model_copy(update={"method": "random-direction"})


def cases() -> list[CaseSpec]:
    return [
        CaseSpec(
            id="one",
            input="Question\nA) yes\nB) no",
            expected="A",
            adapter=TaskAdapterSpec(kind="multiple_choice", choices=["A", "B"]),
        ),
        CaseSpec(id="two", input="Second", expected="A"),
        CaseSpec(id="three", input="Third", expected="A", role="regression"),
        CaseSpec(id="four", input="Fourth", expected="A", role="regression"),
    ]


def request() -> SearchRequest:
    return SearchRequest(
        recipe=RecipeSpec(
            behavior="answer",
            positive=[CaseSpec(id=f"p{i}", input=f"p{i}") for i in range(4)],
            negative=[CaseSpec(id=f"n{i}", input=f"n{i}") for i in range(4)],
            sites=[LeverSite(module=p, parameter=f"{p}.weight") for p in ["layer", "next"]],
        ),
        dial=DialRequest(
            model=ModelSpec(backend="huggingface", model_id="local", revision="0" * 40),
            cases=cases(),
            strengths=[-1, 1],
            seeds=[7],
            generation=GenerationSpec(max_new_tokens=3),
        ),
        validation=[
            c.model_copy(
                update={"id": "v-" + c.id, "input": "new " + str(c.input), "split": "validation"}
            )
            for c in cases()
        ],
        prompt_suffix=" then stop",
    )


def report(outcomes: str) -> EvaluationReport:
    rows = [
        CaseEvaluation(
            case_id=case.id,
            split=case.split,
            role=case.role,
            outcome="pass" if flag == "1" else "fail",
            expected=case.expected,
            output="A) yes" if flag in ("e", "t") else "A" if flag == "1" else "B",
            scorer="exact",
            score=float(flag == "1"),
            reason="fixture",
            finished=flag != "t",
        )
        for case, flag in zip(cases(), outcomes, strict=True)
    ]

    def totals(flags: str) -> GroupSummary:
        return GroupSummary(
            total=len(flags),
            scored=len(flags),
            passed=flags.count("1"),
            failed=len(flags) - flags.count("1"),
            unscored=0,
            accuracy=flags.count("1") / len(flags),
        )

    return EvaluationReport(
        run_id="fixture",
        scope="engineering_fixture",
        complete=True,
        issues=[],
        cases=rows,
        summary=totals(outcomes),
        targets=totals(outcomes[:2]),
        regressions=totals(outcomes[2:]),
        truncation="fail",
    )


def arm(strategy: Strategy, flags: str, original: Arm | None = None) -> Arm:
    return score_arm(strategy, cases(), [report(o) for o in flags.split()], 8, RULE, original)


def test_scope_routes_on_adapter_even_if_regression_and_never_on_answer() -> None:
    spec = SearchRequest.model_validate(
        {**request().model_dump(), "prompt_scope": "multiple_choice"}
    )
    inputs = cases()
    inputs[0] = inputs[0].model_copy(update={"role": "regression", "expected": "B"})
    routed = spec.prompted(inputs)
    assert routed[0].input == str(inputs[0].input) + spec.prompt_suffix
    assert routed[0].expected == "B" and routed[0].role == "regression"
    assert routed[1:] == inputs[1:]
    with pytest.raises(ValueError, match="multiple-choice"):
        spec.prompted(inputs[1:])
    assert plan_search(spec).request_digest != plan_search(request()).request_digest


def test_per_case_guardrail_and_exact_paired_credit() -> None:
    original = arm(ORIGINAL, "1011 0011")
    broken = arm(EDIT, "1101 1101", original)
    good = arm(EDIT, "0111 1111", original)
    option = arm(PROMPT, "0111 0011", original)
    assert broken.result.newly_broken_cases == 1 and not broken.result.eligible
    assert best([broken, good]) == good
    comparison = compare(good, original, [original, option], cases())
    assert (comparison.edit_only, comparison.alternative_only, comparison.net_gain) == (3, 1, 0.5)
    assert comparison.unique_edit_wins == 2 and comparison.unique_positions == [1, 2]
    assert best([option, original]) == original
    # A newly correct regression cannot hide damage to a different one.
    swap = arm(EDIT, "1101", arm(ORIGINAL, "0010"))
    assert swap.result.newly_broken_cases == 1 and not swap.result.eligible


def test_live_formatter_uses_only_the_rendered_options_and_finish_signal() -> None:
    prompt = "A) Returns\nB) Delivery"
    labels = ["A", "B"]
    answer = "A) Returns"
    assert format_choice_output(prompt, answer, labels=labels, finished=True) == "A"
    assert format_choice_output(prompt, answer, labels=labels, finished=False) == answer
    assert format_choice_output(prompt, answer, labels=["A", "A"], finished=True) == answer
    for ambiguous in ("B) Returns", "A) Return", "A) Returns because", "A) Returns\nB) Delivery"):
        assert format_choice_output(prompt, ambiguous, labels=labels, finished=True) == ambiguous


def test_formatter_never_rescues_truncated_or_incomplete_evidence() -> None:
    formatted = ORIGINAL.model_copy(update={"formatted": True})
    original = arm(ORIGINAL, "e011")
    assert arm(formatted, "e011", original).result.target_passes == 1
    assert arm(formatted, "t011", original).result.target_passes == 0
    with pytest.raises(NrlyError, match="complete paired"):
        score_arm(
            EDIT, cases(), [report("1111").model_copy(update={"complete": False})], 5, RULE, None
        )
    with pytest.raises(NrlyError, match="complete paired"):
        score_arm(EDIT, list(reversed(cases())), [report("1111")], 5, RULE, None)


@pytest.mark.parametrize(
    ("base", "prompt", "edit", "check", "control", "advice"),
    [
        ("0011", "0011", "1111", "1111", "1011", "test_edit"),
        ("0011", "0011", "1111", "1111", "1111", "keep_original"),
        ("0011", "0011", "1111", "0001", "0011", "keep_original"),
        ("0011", "1011", "1011", "1011", "0011", "test_alternative"),
        ("0011", "1011", "1111", "1101", "0011", "test_alternative"),
        ("0000", "1000", "1100", "1100", "0000", "keep_original"),
    ],
)
def test_gate_requires_gain_in_both_splits_and_a_random_control(
    base: str,
    prompt: str,
    edit: str,
    check: str,
    control: str,
    advice: str,
) -> None:
    original = arm(ORIGINAL, base)
    simpler = [original, arm(PROMPT, prompt, original)]
    choice = best(simpler)
    candidate = arm(EDIT, edit, original)
    selection = Selection(
        request_digest="0" * 64,
        runtime_fingerprint="a" * 64,
        activation_site="layer.weight",
        edit=EDIT,
        alternative=choice.result.strategy,
        discovery=[a.result for a in [*simpler, candidate]],
        paired=compare(candidate, choice, simpler, cases()),
        discovery_runs=[],
        dial_entries={},
    )
    validation = arm(EDIT, check, original)
    rows = [a.result for a in [*simpler, validation, arm(RANDOM, control, original)]]
    paired = compare(validation, choice, simpler, cases())
    assert decide(selection, rows, paired, RULE)[0] == advice


def test_dry_run_prices_shared_baselines_and_does_no_io(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = request()
    root = tmp_path / "unused"
    path = tmp_path / "request.json"
    path.write_text(canonical_json(spec), encoding="utf-8")
    assert (
        execute(
            parser().parse_args(["--root", str(root), "lever", "search", str(path), "--dry-run"])
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert not root.exists() and result == plan_search(spec).model_dump(mode="json")
    assert result["discovery_runs"] == 6 and result["validation_runs"] == 5
    assert result["generation_token_ceiling"] == 132 and result["contrast_forwards"] == 8


@pytest.mark.parametrize(
    "problem",
    ["prompt", "alias", "suffix", "recipe", "id", "split", "budget", "seeds", "sites", "online"],
)
def test_reject_invalid_design_before_loading_weights(problem: str) -> None:
    data = request().model_dump()
    row = data["validation"][0]
    if problem == "prompt":
        row["input"] = " Third "
    if problem == "alias":
        row.update(input=None, messages=[{"role": "user", "content": "Third"}])
    if problem == "suffix":
        row["input"] = "Third then stop"
    if problem == "recipe":
        data["recipe"]["positive"][0]["input"] = "n2"
    if problem == "id":
        row["id"] = "one"
    if problem == "split":
        row["split"] = "test"
    if problem == "budget":
        data["dial"]["budget"]["max_output_tokens"] = 11
    if problem == "seeds":
        data["dial"]["seeds"] = [7, 8]
    if problem == "sites":
        data["recipe"]["sites"] = [{"module": "layer", "parameter": str(i)} for i in range(33)]
    if problem == "online":
        data["dial"]["model"]["local_files_only"] = False
    with pytest.raises(ValidationError):
        SearchRequest.model_validate(data)


def test_offline_example_and_reject_inconsistent_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "unused"
    args = ["--root", str(root), "lever", "search", "--example"]
    assert execute(parser().parse_args(args)) == 0
    short = json.loads(capsys.readouterr().out)
    assert short["source"] == "recorded_example" and not root.exists()
    assert short["validation"]["original_with_formatter_passes"] == 11
    assert short["validation"]["raw_edit_passes"] == 13
    assert short["validation"]["unique_positions"] == [7]
    assert execute(parser().parse_args([*args, "--case", "7"])) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["case"]["expected"] == "D"
    assert [a["output"] for a in view["answers"]] == ["B", "B", "D", "B"]
    assert [a["passed"] for a in view["answers"]] == [False, False, True, False]
    assert view["selection_digest"] == short["selection_digest"]
    with pytest.raises(NrlyError, match="one-based"):
        execute(parser().parse_args([*args, "--case", "0"]))
    with pytest.raises(NrlyError, match="only with"):
        execute(parser().parse_args([*args[:-1], "input.json", "--case", "1"]))
    assert not root.exists()
    assert execute(parser().parse_args([*args, "--full"])) == 0
    result = SearchResult.model_validate_json(capsys.readouterr().out)
    assert short["selection_digest"] == result.selection_digest
    assert short["generation_runs"] == len(result.selection.discovery_runs) + len(
        result.validation_runs
    )
    for change in ("rows", "advice", "pairs", "selection", "hashes", "totals"):
        data = result.model_dump()
        if change == "rows":
            data["validation"].pop()
        if change == "advice":
            data["reasons"] = ["unearned conclusion"]
        if change == "pairs":
            data["paired"]["edit_only"] += 1
        if change == "selection":
            data["selection"]["runtime_fingerprint"] = "9" * 64
        if change == "hashes":
            data["validation_runs"][0] = data["selection"]["discovery_runs"][0]
        if change == "totals":
            data["validation"][0]["regression_passes"] += 1000
        with pytest.raises(ValidationError):
            SearchResult.model_validate(data)
