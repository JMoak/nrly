"""Local, content-addressed receipts for incremental development measurements.

No run-store search or model load is needed to check a receipt. The public dial
commits to its digest. Neither run handles nor case data travel with an exported lever.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from nrly.artifacts import MAX_MANIFEST_BYTES, read_local_file, write_immutable
from nrly.contracts import (
    Contract,
    ExperimentSpec,
    ModelIdentity,
    NrlyError,
    ProgramSpec,
    RunRecord,
    canonical_json,
    digest,
)
from nrly.evaluation import EvaluationReport, evaluate_run
from nrly.lever_app import DialRequest, LeverPlan, _plan, _program, lever_map, scale_operations
from nrly.lever_contracts import LeverEntry
from nrly.lever_planning import LeverExecutionPlan, plan_dial
from nrly.store import read_bundle

_SHA = r"^[0-9a-f]{64}$"
_Key = tuple[float | None, int]


class RunReference(Contract):
    strength: float | None = Field(ge=-16, le=16)
    seed: int = Field(ge=0, le=2**32 - 1)
    run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    run_digest: str = Field(pattern=_SHA)


class _Receipt(Contract):
    schema_version: Literal["nrly-dial-receipt/1"] = "nrly-dial-receipt/1"
    plan_digest: str = Field(pattern=_SHA)
    request_digest: str = Field(pattern=_SHA)
    strengths: list[float] = Field(min_length=1, max_length=32)
    scorer_version: str = Field(max_length=80)
    runs: list[RunReference] = Field(min_length=2, max_length=33 * 32)


def _local(root: Path, *parts: str) -> Path:
    """Keep the public run and receipt trees separate from private study data."""
    path = root.resolve()
    for part in parts:
        path /= part
        if path.is_symlink() or path.is_junction():
            raise NrlyError("invalid_artifact", "dial reuse requires local directories")
    return path


def save_receipt(
    root: Path,
    plan: LeverPlan,
    request: DialRequest,
    scorer_version: str,
    runs: dict[_Key, RunReference],
) -> str:
    receipt = _Receipt(
        plan_digest=digest(plan),
        request_digest=digest(request),
        strengths=request.strengths,
        scorer_version=scorer_version,
        runs=[
            runs[(strength, seed)]
            for strength in [None, *request.strengths]
            for seed in request.seeds
            if (strength, seed) in runs
        ],
    )
    identifier = digest(receipt)
    write_immutable(
        _local(root, "levers", "dial-receipts"),
        f"{identifier}.json",
        canonical_json(receipt).encode("utf-8"),
    )
    return identifier


def dial_experiment(
    entry: LeverEntry,
    request: DialRequest,
    program: ProgramSpec,
    seed: int,
) -> ExperimentSpec:
    """The very same specification is used for both submission and verification."""
    return ExperimentSpec(
        schema_version="0.3",
        name=f"dial {entry.behavior}"[:160],
        model=request.model,
        program=program,
        generation=request.generation.model_copy(update={"seed": seed}),
        cases=request.cases,
        budget=request.budget,
    )


def _record(root: Path, ref: RunReference) -> RunRecord:
    try:
        record = read_bundle(_local(root, "runs", ref.run_id))
        if record.id != ref.run_id or digest(record) != ref.run_digest:
            raise ValueError("run digest mismatch")
        return record
    except (NrlyError, OSError, ValueError) as exc:
        raise NrlyError(
            "reuse_unavailable",
            "A recorded development run is missing or altered. Restore the local bundles "
            "or run a fresh dial without reuse.",
        ) from exc


def _source(root: Path, entry: LeverEntry) -> tuple[_Receipt, DialRequest, ModelIdentity]:
    if entry.verdict is not None:
        raise NrlyError("lever_refereed", "a refereed lever keeps the edit that was refereed")
    dial = entry.dial
    if dial is None or dial.receipt_digest is None or dial.discovery is None:
        raise NrlyError(
            "reuse_unavailable",
            "This entry has no local dial receipt. Run a fresh dial without reuse first.",
        )
    try:
        raw = read_local_file(
            _local(root, "levers", "dial-receipts"),
            f"{dial.receipt_digest}.json",
            MAX_MANIFEST_BYTES,
        )
        receipt = _Receipt.model_validate_json(raw)
        if digest(receipt) != dial.receipt_digest:
            raise ValueError("receipt digest mismatch")
    except (NrlyError, OSError, ValueError) as exc:
        raise NrlyError(
            "reuse_unavailable",
            "The local dial receipt is missing or altered. Use the original workspace "
            "or run a fresh dial without reuse.",
        ) from exc
    first = receipt.runs[0]
    baseline = _record(root, first)
    identity = baseline.model_identity
    if (
        first.strength is not None
        or first.seed != dial.seeds[0]
        or identity is None
        or not entry.base.matches(identity)
        or identity.fingerprint != dial.runtime_fingerprint
    ):
        raise NrlyError("reuse_mismatch", "the receipt lacks a matching baseline identity")
    try:
        request = DialRequest(
            model=baseline.spec.model,
            budget=baseline.spec.budget,
            cases=baseline.spec.cases,
            generation=dial.generation,
            strengths=receipt.strengths,
            seeds=dial.seeds,
            truncation=dial.truncation,
            rule=dial.rule,
            discovery=dial.discovery.rule,
        )
    except ValueError as exc:
        raise NrlyError("reuse_mismatch", "invalid development request in receipt") from exc
    if (
        digest(request) != receipt.request_digest
        or sorted(request.strengths) != dial.discovery.requested_strengths
        or len(request.cases) != dial.cases
        or baseline.spec
        != dial_experiment(
            entry,
            request,
            ProgramSpec(expected_base=identity.fingerprint),
            first.seed,
        )
        or not evaluate_run(baseline, request.truncation).complete
    ):
        raise NrlyError("reuse_mismatch", "the baseline differs from its recorded dial")
    return receipt, request, identity


def original_request(root: Path, entry_id: str) -> DialRequest:
    """Recover the private input locally. Never include it in shareable output."""
    return _source(root, lever_map(root).get(entry_id))[1]


def dial_report(report: EvaluationReport) -> EvaluationReport:
    """Keep paired outcomes and counts without retaining potentially large answer strings."""
    cases = [case.model_copy(update={"output": None, "expected": None}) for case in report.cases]
    return report.model_copy(update={"cases": cases})


def _check_size(root: Path, receipt: _Receipt, limit: int) -> None:
    total = 0
    for ref in receipt.runs:
        path = _local(root, "runs", ref.run_id, "run.json")
        try:
            total += path.stat().st_size
        except OSError as exc:
            raise NrlyError("reuse_unavailable", "a recorded development run is missing") from exc
        if total > limit:
            raise NrlyError(
                "budget_exceeded", "the recorded development runs exceed the analysis byte limit"
            )


@dataclass(frozen=True)
class Reuse:
    identity: ModelIdentity
    refs: dict[_Key, RunReference]
    reports: dict[_Key, EvaluationReport]

    def preview(self, work: LeverExecutionPlan) -> dict[str, Any]:
        reused = len(self.refs)
        new = work.generation_runs - reused
        return {
            "new_generation_runs": new,
            "new_case_executions": new * work.development_cases,
            "reused_generation_runs": reused,
            "reused_case_executions": reused * work.development_cases,
            "identity_checks": int(new > 0),
            "new_generation_token_ceiling": work.generation_token_ceiling
            // work.generation_runs
            * new,
            "new_generation_wall_limit_seconds": work.generation_wall_limit_seconds
            / work.generation_runs
            * new,
            "scope": "The work plan describes a fresh dial. Incremental counts are upper "
            "bounds. New measurements require the recorded runtime. Reused runs provide "
            "no additional independent evidence.",
            "work_plan": work.model_dump(mode="json"),
        }


def prepare_reuse(
    root: Path,
    entry: LeverEntry,
    request: DialRequest,
    plan: LeverPlan,
    *,
    collect: bool,
    max_run_bytes: int | None = None,
    retain_answers: bool = False,
) -> Reuse:
    """Check every referenced measurement before scheduling any new model work."""
    receipt, previous, identity = _source(root, entry)
    if max_run_bytes is not None:
        _check_size(root, receipt, max_run_bytes)
    if (
        digest(plan) != receipt.plan_digest
        or not set(previous.strengths) <= set(request.strengths)
        or not set(previous.seeds) <= set(request.seeds)
        or request.model_copy(
            update={
                "strengths": previous.strengths,
                "seeds": previous.seeds,
                "discovery": previous.discovery,
            }
        )
        != previous
    ):
        raise NrlyError(
            "reuse_mismatch",
            "Reuse can only add strengths or seeds and adjust discovery "
            "thresholds. Keep the previous settings and cases or run a fresh dial.",
        )
    programs: dict[float | None, ProgramSpec] = {
        None: ProgramSpec(expected_base=identity.fingerprint),
    }
    for strength in previous.strengths:
        operations = scale_operations(plan.unit_operations, strength)
        programs[strength] = _program(operations, entry.base, identity)
    refs: dict[_Key, RunReference] = {}
    reports: dict[_Key, EvaluationReport] = {}
    for ref in receipt.runs:
        key = (ref.strength, ref.seed)
        if key in refs or ref.strength not in programs or ref.seed not in previous.seeds:
            raise NrlyError("reuse_mismatch", "unexpected or duplicate measurement in receipt")
        run = _record(root, ref)
        expected = dial_experiment(entry, request, programs[ref.strength], ref.seed)
        report = evaluate_run(run, request.truncation)
        if (
            run.model_identity != identity
            or run.spec_digest != digest(expected)
            or not report.complete
            or report.scorer_version != receipt.scorer_version
        ):
            raise NrlyError("reuse_mismatch", "a run does not match this dial and scoring policy")
        refs[key] = ref
        if collect:
            reports[key] = report if retain_answers else dial_report(report)
    assert entry.dial is not None
    complete = {
        strength
        for strength in programs
        if all((strength, seed) in refs for seed in previous.seeds)
    }
    if complete != {None, *(point.strength for point in entry.dial.points)}:
        raise NrlyError("reuse_mismatch", "recorded measurements do not cover the dial")
    return Reuse(identity, refs, reports)


def plan_reuse(root: Path, entry_id: str, request: DialRequest) -> dict[str, Any]:
    """Read-only forecast including verification of all reused run bundles."""
    levers = lever_map(root)
    entry = levers.get(entry_id)
    work = plan_dial(root, entry_id, request)
    checked = prepare_reuse(root, entry, request, _plan(root, levers, entry), collect=False)
    return checked.preview(work)
