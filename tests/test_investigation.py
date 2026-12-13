"""Development evidence, conservative baselines, privacy and report UX."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_lever_app import BUDGET, DEVELOPMENT, _pencilled

from nrly.behavior import _formatted, _signal, format_choice
from nrly.cli import execute, parser
from nrly.contracts import CaseSpec, ChatMessage, ModelSpec, NrlyError, TaskAdapterSpec
from nrly.evaluation import CaseEvaluation
from nrly.investigation import (
    Investigation,
    InvestigationRequest,
    investigate,
    summarize_traces,
)
from nrly.investigation_report import render_investigation
from nrly.lever_app import DialRequest, dial_lever, lever_map


def _choice() -> CaseSpec:
    return CaseSpec(
        id="letter",
        expected="B",
        input="Pick one\nA) river\nB) yellow\nC) ladder",
        adapter=TaskAdapterSpec(kind="multiple_choice", choices=["A", "B", "C"]),
    )


def _fail(text: str, *, cut: bool = False) -> CaseEvaluation:
    return CaseEvaluation(
        case_id="a",
        role="target",
        split="discovery",
        outcome="fail",
        output=text,
        expected="B",
        scorer="exact",
        score=0,
        reason="",
        finished=not cut,
    )


@pytest.mark.parametrize(
    "text",
    [
        "B) yellow and blue",
        "B: yellow",
        "B) red",
        "The answer is B",
        "B) yellow\nA) river",
        "D) red",
    ],
)
def test_formatter_refuses_ambiguous_or_invented_options(text: str) -> None:
    assert format_choice(_choice(), text) == text


def test_formatter_is_blind_to_expected_and_never_promotes_truncations() -> None:
    choice = _choice()
    text = "B) yellow"
    assert format_choice(choice, text) == "B"
    assert format_choice(choice.model_copy(update={"expected": "A"}), text) == "B"
    assert _formatted(choice, _fail(text)) == (True, True)
    assert _formatted(choice, _fail(text, cut=True)) == (False, False)
    assert _formatted(choice, _fail("A) river")) == (False, True)
    assert format_choice(choice.model_copy(update={"adapter": None}), text) == text
    assert format_choice(choice.model_copy(update={"input": "B) yellow\nB) blue"}), text) == text
    with pytest.raises(NrlyError):
        _formatted(choice, _fail(text).model_copy(update={"outcome": "unscored"}))


def test_formatter_only_reads_last_user_message() -> None:
    text = "B) yellow"
    messages = [ChatMessage(role="system", content=text), ChatMessage(role="user", content="go")]
    case = _choice().model_copy(update={"input": None, "messages": messages})
    assert format_choice(case, text) == text
    messages.append(ChatMessage(role="assistant", content=text))
    assert format_choice(case, text) == text
    messages.append(ChatMessage(role="user", content=text))
    assert format_choice(case, text) == "B"


def test_literal_loss_is_descriptive_and_bounded() -> None:
    c = CaseSpec(id="a", input="capital?", expected="Rome")
    assert _signal(c, _fail("It's Rome."), _fail("Italy"), False) == "reference_lost"
    assert _signal(c, _fail("Romeo"), _fail("Italy"), False) == "changed_failure"
    assert _signal(c, _fail("Rome."), _fail("Italy", cut=True), False) == "changed_failure"
    assert _signal(c, _fail("Rome.", cut=True), _fail("Italy", cut=True), False) == "both_truncated"
    assert _signal(c, _fail("Rome."), _fail("Rome."), False) == "unchanged"


def _run(root: Path, *arguments: str) -> None:
    assert execute(parser().parse_args(["--root", str(root), "investigate", *arguments])) == 0


def test_installed_example_can_explain_the_difference_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "unused"
    page = tmp_path / "example.html"
    monkeypatch.setattr("nrly.investigation_runs.Runner", lambda *a: pytest.fail("model loaded"))
    _run(root, "--example", "--page", str(page))
    summary = json.loads(capsys.readouterr().out)
    assert summary["gains_recovered_by_formatting"] == 5
    assert summary["single_token_target_gains"]["higher_stop_probability"] == 5
    assert summary["expected_text_disappeared"] == 2
    assert summary["persistent_target_truncations"] == 11
    assert summary["scores"]["prompt"]["broken_regressions"] == 5
    assert "traces" not in summary
    _run(root, "--example", "--full")
    result = Investigation.model_validate_json(capsys.readouterr().out)
    assert result.recorded_nomination == 3 and result.strength == 3.5
    with pytest.raises(ValidationError, match="case, seed or disclosure"):
        tampered = result.model_dump()
        tampered["baselines"][0]["outcomes"][0]["seed"] = 3
        Investigation.model_validate(tampered)
    lost = [
        o.position
        for i, o in enumerate(result.behavior.observations)
        if o.role == "regression" and o.before_passed and not result.baselines[0].outcomes[i].passed
    ]
    assert sorted(lost) == [26, 28, 31, 32, 33]
    assert len(result.traces) == 8 and len(result.runs) == 14
    assert result.work.generation_cases == 80 and result.work.diagnostic_forwards == 32
    assert all(
        a.formatted.target_passes == 13 and not a.formatted_target_disagreements
        for a in result.behavior.arms
    )
    finding = summarize_traces(result)
    assert finding.positions == [4, 11, 14, 15, 20] and finding.top_rank_before_and_after == 5
    assert finding.mean_stop_probability["original"] == pytest.approx(0.0702, abs=1e-4)
    assert finding.mean_stop_probability["edited"] == pytest.approx(0.7003, abs=1e-4)
    rendered = page.read_text(encoding="utf-8")
    assert "Cairo" in rendered and "Havana" in rendered and "99.19%" in rendered
    assert "70.03%" in rendered and "Other site" in rendered
    assert not root.exists()
    with pytest.raises(NrlyError, match="new file"):
        _run(root, "--example", "--page", str(page))
    with pytest.raises(NrlyError, match="offline"):
        _run(root, "--example", "--trace")
    assert page.read_text(encoding="utf-8") == rendered
    with pytest.raises(ValidationError, match="execution plan"):
        Investigation.model_validate({**result.model_dump(), "runs": []})


def test_report_escapes_outputs_and_uses_pinned_inline_styles(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    _run(tmp_path, "--example", "--full")
    item = json.loads(capsys.readouterr().out)
    attack = "</code><script>alert(1)</script><img src=x>"
    item["behavior"]["observations"][0]["answers"]["before"] = attack
    item["parameters"][0] = attack
    item["next_steps"] = [attack]
    page = render_investigation(Investigation.model_validate(item))
    assert "<script" not in page and "<img" not in page
    assert "default-src 'none'" in page and "&lt;script" in page
    css = re.search("<style>(.*)</style>", page).group(1)
    assert base64.b64encode(hashlib.sha256(css.encode()).digest()).decode() in page


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("behavior")
    entry = _pencilled(root)
    cases = [c.model_copy(update={"id": f"secret-test-{i}"}) for i, c in enumerate(DEVELOPMENT)]
    cases[-1] = cases[-1].model_copy(update={"expected": "-111777"})
    result = dial_lever(
        root,
        entry.id,
        DialRequest(
            model=ModelSpec(),
            cases=cases,
            strengths=[1],
            seeds=[7, 11],
            budget=BUDGET,
        ),
    )
    return root, result["entry_id"]


def test_local_cases_are_redacted_and_seeds_remain_paired(
    saved: tuple[Path, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, key = saved
    monkeypatch.setattr("nrly.investigation_runs.Runner", lambda *a: pytest.fail("model loaded"))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    selection = tmp_path / "experiment.json"
    selection.write_text(json.dumps({"entry_id": key, "positions": [12, 1]}))
    page = tmp_path / "behavior.html"
    _run(root, str(selection), "--full", "--page", str(page))
    raw = capsys.readouterr().out
    result = Investigation.model_validate_json(raw)
    assert result.scope == "engineering_fixture"
    assert result.seeds == [7, 11] and result.strength == result.recorded_nomination == 1
    assert result.behavior.target_observations == 12 and result.behavior.target_gains == 12
    assert result.behavior.preview_omitted == 20 and len(result.behavior.observations) == 4
    assert not result.runs and not result.traces
    for text in [raw, page.read_text(encoding="utf8")]:
        assert "secret-test" not in text and "-111777" not in text and "[2,4]" not in text
    _run(root, key, "--case", "12", "--show-answers")
    detail = json.loads(capsys.readouterr().out)
    assert all(c["answers"]["expected"] == "-111777" for c in detail["cases"])
    assert {c["seed"] for c in detail["cases"]} == {7, 11}
    _run(root, key, "--dry-run")
    assert json.loads(capsys.readouterr().out)["generation_cases"] == 0
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "args",
    [
        ["--case", "0"],
        ["--case", "13"],
        ["--case", "1", "--case", "1"],
        ["--strength", "0"],
        ["--strength", "nan"],
        ["--strength", "2"],
        ["--dry-run", "--full"],
        ["--trace", "--dry-run"],
        ["--baselines"],
    ],
)
def test_invalid_and_unsupported_work_fails_before_loading(
    saved: tuple[Path, str],
    args: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("nrly.investigation_runs.Runner", lambda *a: pytest.fail("model loaded"))
    root, key = saved
    with pytest.raises(NrlyError):
        _run(root, key, *args)


def test_aggregate_tampering_cannot_unlock_case_inspection(saved: tuple[Path, str]) -> None:
    root, key = saved
    levers = lever_map(root)
    entry = levers.get(key)
    altered = entry.dial.model_copy(update={"baseline_target_rate": 0.25})
    other = levers.attach_dial(key, altered, entry.operations)
    with pytest.raises(NrlyError, match="verified measurements"):
        investigate(root, InvestigationRequest(entry_id=other.id), show_answers=True)
