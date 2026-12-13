"""Only the exact local measurements committed to a development dial can be reused."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from test_lever_app import BUDGET, DEVELOPMENT, _pencilled

from nrly.contracts import (
    ErrorInfo,
    ExperimentSpec,
    GenerationSpec,
    ModelSpec,
    NrlyError,
    RunRecord,
    canonical_json,
)
from nrly.dial_reuse import original_request, plan_reuse, prepare_reuse
from nrly.lever_app import DialRequest, _plan, dial_lever, lever_map
from nrly.lever_contracts import DiscoveryRule
from nrly.runner import Runner
from nrly.store import read_bundle


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, DialRequest]:
    root = tmp_path_factory.mktemp("dial-source")
    entry = _pencilled(root)
    request = DialRequest(
        model=ModelSpec(),
        cases=DEVELOPMENT,
        strengths=[1],
        seeds=[17],
        generation=GenerationSpec(seed=81),
        budget=BUDGET,
    )
    result = dial_lever(root, entry.id, request)
    assert result["nominated"] == 1 and "reuse" not in result
    return root, result["entry_id"], request


@pytest.fixture
def source(
    tmp_path: Path,
    measured: tuple[Path, str, DialRequest],
) -> tuple[Path, str, DialRequest]:
    root, entry, request = measured
    return shutil.copytree(root, tmp_path / "isolated"), entry, request


def _files(root: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_reuse_measures_only_new_pairs_and_can_repeat_without_a_runner(
    source: tuple[Path, str, DialRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, entry, request = source
    assert original_request(root, entry) == request
    extended = request.model_copy(update={"strengths": [1.0, 0.5], "seeds": [23, 17]})
    before = _files(root)
    planned = plan_reuse(root, entry, extended)
    assert before == _files(root)
    assert planned["reused_generation_runs"] == 2
    assert planned["new_generation_runs"] == 4
    assert planned["identity_checks"] == 1
    assert planned["new_case_executions"] == 4 * len(DEVELOPMENT)
    assert planned["new_generation_token_ceiling"] == 4 * len(DEVELOPMENT) * 32
    assert DEVELOPMENT[0].input not in json.dumps(planned)
    assert DEVELOPMENT[0].id not in json.dumps(planned)
    original_runs = set((root / "runs").iterdir())
    result = dial_lever(root, entry, extended, reuse=True)
    assert result["reuse"] == planned and result["nominated"] == 1
    new_runs = [read_bundle(p) for p in set((root / "runs").iterdir()) - original_runs]
    assert len(new_runs) == 5
    assert sorted(
        run.spec.generation.seed for run in new_runs if run.spec.purpose == "experiment"
    ) == [17, 23, 23, 23]
    revision = result["entry_id"]
    assert original_request(root, revision) == extended
    assert original_request(root, entry) == request
    assert lever_map(root).get(revision).parent_id == entry
    changed = extended.model_copy(update={"discovery": DiscoveryRule(minimum_target_gain=0.5)})
    monkeypatch.setattr("nrly.lever_app.Runner", lambda *a: pytest.fail("unexpected execution"))
    snapshot = _files(root / "runs")
    planned = plan_reuse(root, revision, changed)
    assert planned["new_generation_runs"] == planned["identity_checks"] == 0
    assert planned["reused_generation_runs"] == 6
    rescored = dial_lever(root, revision, changed, reuse=True)
    assert rescored["points"] == result["points"]
    assert rescored["reuse"] == planned
    assert original_request(root, rescored["entry_id"]) == changed
    assert _files(root / "runs") == snapshot
    assert plan_reuse(root, rescored["entry_id"], extended)["new_generation_runs"] == 0


def test_failed_extra_seed_keeps_prior_history_and_only_retries_missing_pair(
    source: tuple[Path, str, DialRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, entry, request = source
    extended = request.model_copy(update={"strengths": [1.0, 0.5], "seeds": [17, 23]})
    submit = Runner.submit

    def fail_one(runner: Runner, spec: ExperimentSpec) -> RunRecord:
        # Inject a single failed worker attempt into the otherwise real run store.
        if (
            spec.generation.seed == 23
            and spec.program.operations
            and spec.program.operations[0].factor == 1
        ):
            queued, _ = runner.store.create(spec)
            failed = queued.model_copy(
                update={
                    "status": "failed",
                    "error": ErrorInfo(code="worker_failure", message="injected for retry test"),
                }
            )
            runner.store.save(failed)
            return failed
        return submit(runner, spec)

    with monkeypatch.context() as patch:
        patch.setattr(Runner, "submit", fail_one)
        partial = dial_lever(root, entry, extended, reuse=True)
    assert [point["strength"] for point in partial["points"]] == [0.5]
    assert partial["nominated"] is None
    assert len(partial["failed"]) == 1
    failure = partial["failed"][0]
    assert failure["seed"] == 23 and failure["error_code"] == "worker_failure"
    assert "retry" in failure and failure["arm"] == "strength=1.0"
    assert lever_map(root).get(entry).strength == 1
    retry = plan_reuse(root, partial["entry_id"], extended)
    assert retry["new_generation_runs"] == 1 and retry["reused_generation_runs"] == 5
    complete = dial_lever(root, partial["entry_id"], extended, reuse=True)
    assert complete["nominated"] == 1 and complete["failed"] == []
    assert read_bundle(root / "runs" / failure["run_id"]).status == "failed"


def test_collected_reports_keep_only_scoring_data_and_respect_byte_limit(
    source: tuple[Path, str, DialRequest],
) -> None:
    root, entry, request = source
    levers = lever_map(root)
    revision = levers.get(entry)
    plan = _plan(root, levers, revision)
    with pytest.raises(NrlyError, match="byte limit"):
        prepare_reuse(root, revision, request, plan, collect=True, max_run_bytes=1)
    reuse = prepare_reuse(root, revision, request, plan, collect=True)
    assert reuse.reports[1.0, 17].cases[0].outcome == "pass"
    assert all(
        case.output is None and case.expected is None
        for report in reuse.reports.values()
        for case in report.cases
    )


def test_settings_and_seed_removal_fail_before_execution(
    source: tuple[Path, str, DialRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, entry, request = source
    monkeypatch.setattr("nrly.lever_app.Runner", lambda *a: pytest.fail("unexpected execution"))
    changes = [
        {"model": request.model.model_copy(update={"local_files_only": False})},
        {"seeds": [18]},
        {"strengths": [0.5]},
        {"truncation": "fail"},
        {"budget": BUDGET.model_copy(update={"wall_seconds": 61})},
        {"generation": GenerationSpec(seed=17)},
        {"generation": GenerationSpec(seed=81, max_new_tokens=31)},
        {"rule": request.rule.model_copy(update={"alpha": 0.04})},
        {"cases": list(reversed(request.cases))},
        {"cases": [request.cases[0].model_copy(update={"expected": "9"}), *request.cases[1:]]},
    ]
    for change in changes:
        revised = request.model_copy(update=change)
        with pytest.raises(NrlyError, match="only add strengths"):
            dial_lever(root, entry, revised, reuse=True)


def test_runtime_mismatch_stops_before_new_generation(
    source: tuple[Path, str, DialRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, entry, request = source
    run = read_bundle(next((root / "runs").iterdir()))
    assert run.model_identity is not None
    other = run.model_identity.model_copy(update={"fingerprint": "a" * 64})
    monkeypatch.setattr("nrly.lever_app._local_identity", lambda *args: other)
    before = _files(root / "runs")
    with pytest.raises(NrlyError, match="loaded runtime differs"):
        dial_lever(
            root,
            entry,
            request.model_copy(update={"strengths": [1.0, 2.0]}),
            reuse=True,
        )
    assert before == _files(root / "runs")


@pytest.mark.parametrize("damage", ["missing", "altered", "receipt", "plan"])
def test_reuse_rejects_missing_and_rechecksummed_artifacts(
    source: tuple[Path, str, DialRequest],
    damage: str,
) -> None:
    root, entry, request = source
    receipt = next((root / "levers" / "dial-receipts").glob("*.json"))
    data = json.loads(receipt.read_bytes())
    run = root / "runs" / data["runs"][-1]["run_id"]
    if damage == "missing":
        (run / "manifest.json").unlink()
    elif damage == "altered":
        # The bundle's own checksum now agrees. The receipt must independently reject it.
        record = json.loads((run / "run.json").read_bytes())
        record["samples"][0]["output"] = "8"
        raw = canonical_json(record).encode()
        (run / "run.json").write_bytes(raw)
        manifest = json.loads((run / "manifest.json").read_bytes())
        manifest["run_sha256"] = hashlib.sha256(raw).hexdigest()
        (run / "manifest.json").write_bytes(canonical_json(manifest).encode())
        assert read_bundle(run).samples[0].output == "8"
    elif damage == "receipt":
        data["runs"][-1]["run_id"] = data["runs"][0]["run_id"]
        receipt.write_bytes(canonical_json(data).encode())
    else:
        path = next((root / "levers" / "plans").glob("*.json"))
        plan = json.loads(path.read_bytes())
        plan["unit_operations"][0]["factor"] = 2
        path.write_bytes(canonical_json(plan).encode())
    with pytest.raises(NrlyError) as error:
        plan_reuse(root, entry, request)
    assert error.value.code in {"reuse_unavailable", "reuse_mismatch"}


def test_history_is_local_and_legacy_entries_remain_readable(
    source: tuple[Path, str, DialRequest],
    tmp_path: Path,
) -> None:
    root, entry, request = source
    levers = lever_map(root)
    revision = levers.get(entry)
    assert revision.dial is not None
    legacy = levers.attach_dial(
        entry,
        revision.dial.model_copy(update={"receipt_digest": None}),
        revision.operations,
    )
    with pytest.raises(NrlyError, match="fresh dial"):
        plan_reuse(root, legacy.id, request)
    destination = levers.export(entry, tmp_path / "portable")
    imported = lever_map(tmp_path / "other").import_bundle(destination)
    assert imported == revision
    with pytest.raises(NrlyError, match="original workspace"):
        original_request(tmp_path / "other", imported.id)
    with pytest.raises(NrlyError, match="original workspace"):
        plan_reuse(tmp_path / "other", imported.id, request)
    receipt = next((root / "levers" / "dial-receipts").glob("*.json"))
    for ref in json.loads(receipt.read_bytes())["runs"]:
        assert all(ref["run_id"].encode() not in raw for raw in _files(destination).values())
