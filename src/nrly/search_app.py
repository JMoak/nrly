"""Measure site effects with ordinary isolated runs. Freeze choices before validation."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from pydantic import Field

from nrly.artifacts import MAX_MANIFEST_BYTES, checked_handle, read_local_file, write_immutable
from nrly.behavior import _formatted
from nrly.contracts import (
    CaseSpec,
    Contract,
    ModelIdentity,
    NrlyError,
    ProgramSpec,
    canonical_json,
    digest,
)
from nrly.dial_reuse import RunReference, _local, _record, dial_experiment, dial_report
from nrly.evaluation import EvaluationReport, evaluate_run
from nrly.lever_app import (
    LeverPlan,
    _program,
    lever_map,
    record_dial,
    register_direction,
    scale_operations,
)
from nrly.lever_contracts import LeverEntry, operations_digest
from nrly.runner import Runner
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
    uses_formatter,
    validation_strategies,
)


@dataclass(frozen=True)
class Site:
    entry: LeverEntry
    plan: LeverPlan
    separation: float
    recorded_refs: dict[tuple[float | None, int], RunReference] | None = None


@contextmanager
def _cache(path: Path) -> Iterator[None]:
    previous = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(path.resolve())
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = previous


def _prepare(
    root: Path,
    request: SearchRequest,
) -> tuple[ModelIdentity, dict[str, Site]]:
    """Observe each contrast once across sites, then fit each one separately."""
    from nrly.backends.huggingface import HuggingFaceBackend
    from nrly.recipes import backend_activations, derive

    recipe = request.recipe
    store = lever_map(root).tensors
    sites = {}
    with HuggingFaceBackend(request.dial.model) as backend:
        observe = backend_activations(backend, recipe)
        observed = observe(
            [*recipe.positive, *recipe.negative],
            list(dict.fromkeys(s.module for s in recipe.sites)),
        )
        for site in recipe.sites:
            one = recipe.model_copy(update={"sites": [site]})
            derivation = derive(one, lambda cases, modules: observed, backend.identity, store)
            entry, plan = register_direction(root, backend, derivation, 0)
            sites[site.parameter] = Site(entry, plan, derivation.scores[0].separation)
        backend.verify_base_unchanged()
        return backend.identity, sites


class Answer(Contract):
    strategy: Strategy
    seed: int
    output: str
    truncated: bool
    passed: bool
    passed_with_formatter: bool | None


class CaseInspection(Contract):
    """Only for explicit local inspection. Never part of a search result."""

    selection_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    position: int = Field(ge=1, le=10000)
    case: CaseSpec
    answers: list[Answer] = Field(min_length=4, max_length=128)


class _Pointer(Contract):
    directory: str = Field(pattern="^[a-f0-9]{32}$")
    digest: str = Field(pattern="^[a-f0-9]{64}$")


@dataclass
class Measurements:
    runner: Runner | None
    directory: Path
    request: SearchRequest
    identity: ModelIdentity
    sites: dict[str, Site]
    runs: list[str] = field(default_factory=list)
    inspect_position: int | None = None
    preview: list[Answer] = field(default_factory=list)

    def measure(
        self,
        strategy: Strategy,
        cases: list[CaseSpec],
    ) -> tuple[list[EvaluationReport], list[RunReference], int]:
        dial = self.request.dial
        entry = next(iter(self.sites.values())).entry
        program = ProgramSpec(expected_base=self.identity.fingerprint)
        if strategy.parameter is not None:
            site = self.sites[strategy.parameter]
            entry = site.entry
            operations = (
                site.plan.unit_operations
                if strategy.method == "edit"
                else site.plan.controls["random-direction"]
            )
            assert strategy.strength is not None
            program = _program(
                scale_operations(operations, strategy.strength), entry.base, self.identity
            )
        if strategy.method == "prompt":
            cases = self.request.prompted(cases)
        reports = []
        refs = []
        tokens = 0
        for seed in dial.seeds:
            spec = dial_experiment(entry, dial.model_copy(update={"cases": cases}), program, seed)
            filename = f"run-{len(self.runs):03}.json"
            if self.runner is None:
                ref = RunReference.model_validate_json(
                    read_local_file(self.directory, filename, 4096)
                )
                if ref.strength != strategy.strength or ref.seed != seed:
                    raise NrlyError("search_mismatch", "the saved run reference changed")
                run = _record(self.directory.parent.parent, ref)
            else:
                run = self.runner.wait(self.runner.submit(spec).id)
                ref = RunReference(
                    strength=strategy.strength, seed=seed, run_id=run.id, run_digest=digest(run)
                )
                write_immutable(self.directory, filename, canonical_json(ref).encode())
            if run.status != "succeeded" or run.error is not None:
                raise NrlyError(
                    "search_incomplete",
                    f"Run {run.id} ended with {run.status}. "
                    "The search stopped without recommending a candidate.",
                )
            if (
                run.model_identity != self.identity
                or run.spec != spec
                or run.spec_digest != digest(spec)
            ):
                raise NrlyError("search_mismatch", "the measurement differs from the pinned job")
            report = evaluate_run(run, dial.truncation)
            if not report.complete:
                raise NrlyError(
                    "search_incomplete",
                    f"Unscored observations in run {run.id}. "
                    "Check the truncation policy and token budget.",
                )
            if self.inspect_position is not None and cases[0].split == "validation":
                index = self.inspect_position - 1
                row = report.cases[index]
                assert row.output is not None
                self.preview.append(
                    Answer(
                        strategy=strategy,
                        seed=seed,
                        output=row.output,
                        truncated=row.finished is False,
                        passed=row.outcome == "pass",
                        passed_with_formatter=_formatted(self.request.validation[index], row)[0]
                        if uses_formatter(self.request)
                        else None,
                    )
                )
            reports.append(report)
            self.runs.append(ref.run_digest)
            refs.append(ref)
            tokens += run.output_tokens
        return reports, refs, tokens


@dataclass
class Stage:
    measurements: Measurements
    cases: list[CaseSpec]
    arms: list[Arm] = field(default_factory=list)

    def add(self, strategy: Strategy) -> tuple[list[EvaluationReport], list[RunReference]]:
        req = self.measurements.request
        reports, refs, tokens = self.measurements.measure(strategy, self.cases)
        strategies = [strategy]
        if uses_formatter(req):
            strategies.append(strategy.model_copy(update={"formatted": True}))
        for option in strategies:
            arm = score_arm(
                option,
                self.cases,
                reports,
                tokens,
                req.dial.discovery,
                self.arms[0] if self.arms else None,
            )
            self.arms.append(arm)
        return [dial_report(report) for report in reports], refs

    def get(self, strategy: Strategy) -> Arm:
        return next(a for a in self.arms if a.result.strategy == strategy)

    @property
    def alternatives(self) -> list[Arm]:
        return [a for a in self.arms if a.result.strategy.method in ("original", "prompt")]


def _screen(root: Path, measurements: Measurements) -> Selection:
    request = measurements.request.dial
    stage = Stage(measurements, request.cases)
    baseline, base_refs = stage.add(Strategy(method="original"))
    stage.add(Strategy(method="prompt"))
    entries = {}
    for parameter, site in measurements.sites.items():
        refs: dict[tuple[float | None, int], RunReference] = {(None, r.seed): r for r in base_refs}
        points = {}
        for strength in sorted(request.strengths):
            reports, handles = stage.add(
                Strategy(method="edit", parameter=parameter, strength=strength)
            )
            refs.update({(strength, r.seed): r for r in handles})
            ops = scale_operations(site.plan.unit_operations, strength)
            points[strength] = (operations_digest(ops), reports)
        if measurements.runner is None:
            if refs != site.recorded_refs:
                raise NrlyError("search_mismatch", "the search and dial reference different runs")
            entry = site.entry
        else:
            entry, _ = record_dial(
                root, site.entry, site.plan, request, measurements.identity, baseline, points, refs
            )
        entries[parameter] = entry.id
    edit = best([a for a in stage.arms if a.result.strategy.method == "edit"])
    option = best(stage.alternatives)
    choice = Selection(
        request_digest=digest(measurements.request),
        runtime_fingerprint=measurements.identity.fingerprint,
        activation_site=max(measurements.sites, key=lambda p: measurements.sites[p].separation),
        edit=edit.result.strategy,
        alternative=option.result.strategy,
        discovery=[a.result for a in stage.arms],
        paired=compare(edit, option, stage.alternatives, stage.cases),
        discovery_runs=list(measurements.runs),
        dial_entries=entries,
    )
    return choice


def _validate(measurements: Measurements, choice: Selection) -> SearchResult:
    req = measurements.request
    stage = Stage(measurements, req.validation)
    for strategy in validation_strategies(choice):
        stage.add(strategy)
    paired = compare(
        stage.get(choice.edit), stage.get(choice.alternative), stage.alternatives, stage.cases
    )
    validation = [a.result for a in stage.arms]
    advice, reasons = decide(choice, validation, paired, req.dial.discovery)
    return SearchResult(
        plan=plan_search(req),
        selection=choice,
        selection_digest=digest(choice),
        validation=validation,
        paired=paired,
        validation_runs=measurements.runs[len(choice.discovery_runs) :],
        advice=advice,
        reasons=reasons,
    )


def index_result(directory: Path, result: SearchResult) -> None:
    write_immutable(
        directory.parent / "completed",
        f"{result.selection_digest}.json",
        canonical_json({"directory": directory.name, "digest": digest(result)}).encode(),
    )


def search_levers(
    root: Path,
    request: SearchRequest,
    model_cache: Path | None = None,
) -> SearchResult:
    request = SearchRequest.model_validate(request.model_dump(), strict=True)
    # One workspace lease from fitting through validation. A failed run and all
    # prior measurements remain available, but never enter a partial ranking.
    with Runner(root, model_cache) as runner:
        directory = _local(root, "searches", uuid4().hex)
        write_immutable(directory, "plan.json", canonical_json(plan_search(request)).encode())
        with _cache(runner.model_cache):
            identity, sites = _prepare(root, request)
        measurements = Measurements(runner, directory, request, identity, sites)
        choice = _screen(root, measurements)
        write_immutable(directory, "selection.json", canonical_json(choice).encode())
        result = _validate(measurements, choice)
        write_immutable(directory, "result.json", canonical_json(result).encode())
        index_result(directory, result)
        return result


def verify_search(root: Path, request: SearchRequest, selection_digest: str) -> SearchResult:
    """Re-score all stored generations without a model, new runs or store writes."""
    return _replay(root, request, selection_digest, None)[0]


def inspect_validation(
    root: Path, request: SearchRequest, selection_digest: str, position: int
) -> CaseInspection:
    if not 1 <= position <= len(request.validation):
        raise NrlyError("invalid_request", "Use a one-based position in the validation list.")
    _, answers = _replay(root, request, selection_digest, position)
    return CaseInspection(
        selection_digest=selection_digest,
        position=position,
        case=request.validation[position - 1],
        answers=answers,
    )


def _replay(
    root: Path,
    request: SearchRequest,
    selection_digest: str,
    position: int | None,
) -> tuple[SearchResult, list[Answer]]:
    from nrly.dial_influence import verified_development

    request = SearchRequest.model_validate(request.model_dump(), strict=True)
    try:
        pointer = _Pointer.model_validate_json(
            read_local_file(
                _local(root, "searches", "completed"),
                f"{checked_handle(selection_digest)}.json",
                1024,
            )
        )
        directory = _local(root, "searches", pointer.directory)
        expected = SearchResult.model_validate_json(
            read_local_file(directory, "result.json", MAX_MANIFEST_BYTES)
        )
        if (
            expected.selection_digest != selection_digest
            or digest(expected) != pointer.digest
            or plan_search(request) != expected.plan
            or read_local_file(directory, "plan.json", MAX_MANIFEST_BYTES)
            != canonical_json(expected.plan).encode()
            or read_local_file(directory, "selection.json", MAX_MANIFEST_BYTES)
            != canonical_json(expected.selection).encode()
        ):
            raise ValueError("search or input changed")
        sites = {}
        identity = None
        for site in request.recipe.sites:
            dev = verified_development(root, expected.selection.dial_entries[site.parameter])
            derivation = dev.entry.derivation
            if (
                derivation is None
                or dev.request != request.dial
                or derivation.recipe != request.recipe.model_copy(update={"sites": [site]})
                or dev.reuse.identity.fingerprint != expected.selection.runtime_fingerprint
            ):
                raise ValueError("dial belongs to another search")
            identity = dev.reuse.identity
            sites[site.parameter] = Site(
                dev.entry, dev.plan, derivation.scores[0].separation, dev.reuse.refs
            )
        assert identity is not None
        measurements = Measurements(
            None, directory, request, identity, sites, inspect_position=position
        )
        choice = _screen(root, measurements)
        if choice != expected.selection or _validate(measurements, choice) != expected:
            raise ValueError("recomputed results differ")
        return expected, measurements.preview
    except (ValueError, KeyError, NrlyError, OSError) as exc:
        raise NrlyError(
            "search_mismatch",
            "Cannot reproduce this search. Check the original "
            "request, selection digest, workspace, dials and run bundles.",
        ) from exc
