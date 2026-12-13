"""Operator workflows from a portable, offline example through local refinement."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_discovery_usability import measure
from test_lever_app import BUDGET, DEVELOPMENT, _pencilled
from test_levers import FLAT, HELPS

from nrly.cli import execute, parser
from nrly.contracts import ModelSpec, NrlyError, canonical_json
from nrly.exploration import DialExploration
from nrly.lever_app import DialRequest, lever_map
from nrly.lever_contracts import Dial
from nrly.refinement import neighboring_strengths


def invoke(root: Path, *args: str) -> int:
    return execute(parser().parse_args(["--root", str(root), "lever", *args]))


def test_packaged_example_and_export_are_explorable_without_a_store(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nrly.lever_app.Runner", lambda *a: pytest.fail("unexpected execution"))
    root = tmp_path / "absent"
    export = tmp_path / "dial.json"
    assert invoke(root, "explore", "--example", "--save-dial", str(export)) == 0
    saved = json.loads(capsys.readouterr().out)
    dial = Dial.model_validate_json(export.read_bytes())
    assert saved["recorded_nomination"] == dial.nominated
    assert saved["cases"] == 40 and dial.discovery is not None
    assert saved["suggested_strength"] == dial.discovery.suggested_strength
    page = tmp_path / "review.html"
    assert (
        invoke(
            root,
            "explore",
            "--dial",
            str(export),
            "--page",
            str(page),
            "--min-gain-pp",
            "100",
            "--max-broken-pct",
            "0",
            "--full",
        )
        == 0
    )
    result = DialExploration.model_validate_json(capsys.readouterr().out)
    assert result.selection.suggested_strength is None
    assert result.selection.rule.minimum_target_gain == 1
    assert result.selection.rule.maximum_new_failure_rate == 0
    assert result.recorded_selection == dial.discovery
    assert result.recorded_nomination == dial.nominated
    original = page.read_bytes()
    assert b"Your rule" in original and b"Recorded rule" in original
    assert b"Leave one case out" not in original  # standalone aggregates lack paired observations
    sample = tmp_path / "example.html"
    assert invoke(root, "explore", "--example", "--page", str(sample)) == 0
    rendered = sample.read_text(encoding="utf-8")
    assert "4 of 24" in rendered and "1 of 24" in rendered
    assert "Strength changed in <b>3 of 40</b>" in rendered
    assert "Strength changed in <b>15 of 40</b>" in rendered
    assert "6 of 24" in rendered and "Strength 3.5" in rendered
    with pytest.raises(NrlyError, match="local entry"):
        invoke(root, "explore", "--dial", str(export), "--with-influence", "--page", str(page))
    with pytest.raises(NrlyError, match="never overwritten"):
        invoke(root, "explore", "--example", "--page", str(page))
    assert page.read_bytes() == original and not root.exists()
    with pytest.raises(ValidationError):
        invoke(root, "explore", "--example", "--min-gain-pp", "nan")


def test_portable_export_retains_observations_without_forwarding_arbitrary_notes(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    source = tmp_path / "external.json"
    target = tmp_path / "safe.json"
    dial = measure({1: [HELPS]})
    content = dial.model_dump()
    content["discovery"]["reason"] = "private-canary"
    source.write_text(json.dumps(content), encoding="utf-8")
    invoke(
        tmp_path,
        "explore",
        "--dial",
        str(source),
        "--min-gain-pp",
        "50",
        "--save-dial",
        str(target),
    )
    assert "private-canary" not in capsys.readouterr().out
    assert Dial.model_validate_json(target.read_bytes()) == dial
    with pytest.raises(FileExistsError):
        invoke(tmp_path, "explore", "--dial", str(source), "--save-dial", str(target))


@pytest.mark.parametrize(
    ("center", "requested", "expected"),
    [
        (3, [0.5, 1, 1.5, 2, 3], [2.5, 3.5]),
        (-3, [-3, -2, -1, 1], [-3.5, -2.5]),
        (1, [-3, 1, 1.5], [0.5, 1.25]),
        (16, [16], [8]),
        (-16, [-16, -15], [-15.5]),
        (1, [0.5, 1, 2], [0.75, 1.5]),
    ],
)
def test_neighbor_proposals_respect_gaps_sign_and_bounds(
    center: float, requested: list[float], expected: list[float]
) -> None:
    # Missing measurements remain part of the requested grid and will be retried.
    dial = measure({center: [HELPS]}, requested=requested)
    assert neighboring_strengths(dial) == expected


def test_no_candidate_has_no_implicit_center() -> None:
    with pytest.raises(NrlyError, match="--add-strength"):
        neighboring_strengths(measure({1: [FLAT]}))


def test_real_cli_round_trip_adds_neighbors_and_keeps_private_cases_local(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    root = tmp_path / "local"
    origin = _pencilled(root)
    request = DialRequest(
        model=ModelSpec(), cases=DEVELOPMENT, strengths=[1], seeds=[0], budget=BUDGET
    )
    path = tmp_path / "initial.json"
    path.write_text(canonical_json(request), encoding="utf-8")
    assert invoke(root, "dial", origin.id, str(path)) == 0
    entry = json.loads(capsys.readouterr().out)["entry_id"]
    assert invoke(root, "dial", entry, str(path), "--reuse", "--dry-run") == 0
    assert json.loads(capsys.readouterr().out)["new_generation_runs"] == 0
    path.unlink()  # the user no longer needs the original request
    assert invoke(root, "refine", entry, "--neighbors", "--dry-run") == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["added_strengths"] == [0.5, 1.5]
    assert preview["new_generation_runs"] == preview["reused_generation_runs"] == 2
    with pytest.raises(NrlyError, match="distinct"):
        invoke(root, "refine", entry, "--add-strength", "1")
    with pytest.raises(NrlyError, match="Nothing to retry"):
        invoke(root, "refine", entry, "--retry-missing")
    assert invoke(root, "refine", entry, "--neighbors") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["reuse"]["new_case_executions"] == 24
    assert result["nominated"] == 1 and not result["failed"]
    revision = result["entry_id"]
    assert lever_map(root).get(revision).parent_id == entry
    assert invoke(root, "influence", revision, "--min-gain-pp", "95") == 0
    influence = json.loads(capsys.readouterr().out)
    assert influence["scope"] == "engineering_fixture" and influence["changed_cases"] == 0
    assert influence["rule"]["minimum_target_gain"] == 0.95
    assert invoke(root, "explore", revision, "--full") == 0
    analysis = json.loads(capsys.readouterr().out)
    assert [row["strength"] for row in analysis["points"]] == [0.5, 1, 1.5]
    report = tmp_path / "local.html"
    invoke(root, "explore", revision, "--with-influence", "--page", str(report))
    html = report.read_text(encoding="utf-8")
    assert "Leave one case out" in html and "0 of 12" in html
    assert all(case.id not in html and case.input not in html for case in DEVELOPMENT)
    public = json.dumps([result, preview, analysis, influence])
    assert all(case.id not in public and case.input not in public for case in DEVELOPMENT)
    assert len(list((root / "runs").iterdir())) == 6  # 4 measurements and 2 identity checks
