"""Plan and run bounded, exploratory comparisons using nrly's ordinary isolated workers."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field

from nrly.behavior import Behavior, Score, compare_reference
from nrly.contracts import (
    CaptureSpec,
    CaseSpec,
    Contract,
    DiagnosticSpec,
    ExperimentSpec,
    NrlyError,
    ProgramSpec,
    RunRecord,
    SampleResult,
    digest,
)
from nrly.dial_influence import Development
from nrly.dial_reuse import _record
from nrly.evaluation import EvaluationReport, evaluate_run
from nrly.lever_app import _program, scale_operations
from nrly.runner import Runner
from nrly.study_contracts import ComparatorSpec

type ArmName = Literal["original", "edited", "random-direction", "wrong-site"]
type ReferenceName = Literal["prompt", "generation"]
type RunKind = Literal[
    "original", "edited", "random-direction", "wrong-site", "prompt", "generation"
]

PROMPT_SUFFIX = " Reply with the answer only, no other words."


class WorkPlan(Contract):
    generation_runs: int = Field(ge=0)
    generation_cases: int = Field(ge=0)
    generation_token_ceiling: int = Field(ge=0)
    trace_runs: int = Field(ge=0)
    diagnostic_forwards: int = Field(ge=0)
    trace_positions: list[int] = Field(max_length=12)
    trace_arms: list[ArmName] = Field(max_length=4)
    prompt_suffix: str | None
    comparison_max_new_tokens: int | None
    wall_seconds_ceiling: float = Field(ge=0)


class Evidence(Contract):
    arm: RunKind
    run_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    spec_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    seed: int = Field(ge=0, le=2**32 - 1)


class ReferenceOutcome(Contract):
    position: int = Field(ge=1, le=10000)
    seed: int = Field(ge=0, le=2**32 - 1)
    passed: bool
    truncated: bool
    output: str | None = Field(default=None, max_length=512, exclude_if=lambda v: v is None)
    clipped: bool = Field(default=False, exclude_if=lambda v: not v)


class Reference(Contract):
    method: ReferenceName
    strict: Score
    outcomes: list[ReferenceOutcome] = Field(min_length=1, max_length=384)


def paired_reference(
    data: Development,
    behavior: Behavior,
    name: ReferenceName,
    reports: list[EvaluationReport],
) -> Reference:
    score = compare_reference(data, reports)
    by_seed = dict(zip(data.dial.seeds, reports, strict=True))
    outcomes = []
    for observation in behavior.observations:
        row = by_seed[observation.seed].cases[observation.position - 1]
        output = row.output if observation.answers is not None else None
        outcomes.append(
            ReferenceOutcome(
                position=observation.position,
                seed=observation.seed,
                passed=row.outcome == "pass",
                truncated=row.finished is False,
                output=output[:512] if output is not None else None,
                clipped=output is not None and len(output) > 512,
            )
        )
    return Reference(method=name, strict=score, outcomes=outcomes)


class Probe(Contract):
    arm: ArmName
    answer_logprob: float = Field(le=0)
    first_token_probability: float = Field(ge=0, le=1)
    first_token_rank: int = Field(ge=1)
    eos_after_answer: float = Field(ge=0, le=1)
    prompt_activation_delta_l2: float = Field(ge=0)
    changed_elements: int = Field(ge=0)


class Trace(Contract):
    position: int = Field(ge=1, le=10000)
    answer_tokens: int = Field(ge=1, le=128)
    activation_width: int = Field(ge=1, le=4096)
    probes: list[Probe] = Field(min_length=2, max_length=4)


@dataclass(frozen=True)
class Job:
    arm: RunKind
    spec: ExperimentSpec
    positions: tuple[int, ...] = ()


def _original(data: Development) -> ProgramSpec:
    return ProgramSpec(expected_base=data.reuse.identity.fingerprint)


def _comparisons(data: Development) -> list[Job]:
    request = data.request
    generation = request.generation
    cap = min(
        32768, generation.max_new_tokens * 2, request.budget.max_output_tokens // len(request.cases)
    )
    if cap <= generation.max_new_tokens:
        raise NrlyError(
            "budget_exceeded",
            "The dial budget cannot increase the token limit for every case. "
            "Omit --baselines or run a new dial with more output budget.",
        )
    prompt = ComparatorSpec(name="answer only", kind="prompt", suffix=PROMPT_SUFFIX)
    longer = ComparatorSpec(
        name="longer answer",
        kind="generation",
        generation=generation.model_copy(update={"max_new_tokens": cap, "seed": 0}),
    )
    jobs = []
    for comparator in (prompt, longer):
        assert comparator.kind in ("prompt", "generation")
        try:
            cases = comparator.transform_cases(request.cases)
        except ValueError as exc:
            raise NrlyError("invalid_request", "cannot append the comparison prompt") from exc
        for seed in request.seeds:
            jobs.append(
                Job(
                    comparator.kind,
                    ExperimentSpec(
                        schema_version="0.3",
                        name=f"investigate {comparator.name}",
                        model=request.model,
                        cases=cases,
                        program=_original(data),
                        generation=(comparator.generation or generation).model_copy(
                            update={"seed": seed}
                        ),
                        budget=request.budget,
                    ),
                )
            )
    return jobs


def _trace_jobs(root: Path, data: Development, strength: float, positions: list[int]) -> list[Job]:
    if not positions:
        raise NrlyError(
            "trace_unavailable", "No changed answer with a reference. Choose a --case position."
        )
    if len(data.entry.sites) != 1:
        raise NrlyError("trace_unavailable", "tracing requires a single edited site")
    site = data.entry.sites[0]
    request = data.request
    # No sampling. A fixed prefix and model define the logits, independent of seed.
    seed = request.seeds[0]
    original = _record(root, data.reuse.refs[None, seed])
    lengths = {s.case_id: s.input_tokens for s in original.samples}
    groups: dict[int, list[int]] = defaultdict(list)
    for position in positions:
        case = request.cases[position - 1]
        size = lengths[case.id]
        if not size or not case.expected or not case.expected.strip() or len(case.expected) > 4096:
            raise NrlyError(
                "trace_unavailable", f"Case {position} needs a prompt length and a short reference."
            )
        groups[size].append(position)

    def program(name: ArmName) -> ProgramSpec:
        if name == "original":
            return _original(data)
        ops = data.plan.unit_operations if name == "edited" else data.plan.controls[name]
        return _program(scale_operations(ops, strength), data.entry.base, data.reuse.identity)

    arms: list[ArmName] = ["original", "edited"]
    if "random-direction" in data.plan.controls:
        arms.append("random-direction")
    if "wrong-site" in data.plan.controls:
        arms.append("wrong-site")
    jobs = []
    for length, group in groups.items():
        # Same absolute last-prompt index throughout a worker. Never capture a future token.
        capture = CaptureSpec(
            target=site.module,
            source=site.side,
            invocation="first",
            token_positions=[length - 1],
            max_elements=4096,
        )
        cases = []
        for position in group:
            source = request.cases[position - 1]
            cases.append(
                CaseSpec(
                    id=source.id,
                    input=source.input,
                    messages=source.messages,
                    role=source.role,
                    split=source.split,
                    continuation=source.expected,
                )
            )
        for arm in arms:
            jobs.append(
                Job(
                    arm,
                    ExperimentSpec(
                        schema_version="0.3",
                        name=f"investigate trace {arm}",
                        model=request.model,
                        cases=cases,
                        program=program(arm),
                        budget=request.budget,
                        generation=request.generation.model_copy(update={"seed": seed}),
                        diagnostics=DiagnosticSpec(top_k=0, max_tokens=128, measure_eos=True),
                        captures=[capture],
                    ),
                    tuple(group),
                )
            )
    return jobs


def plan_runs(
    root: Path,
    data: Development,
    strength: float,
    *,
    baselines: bool,
    trace: bool,
    positions: list[int],
) -> tuple[WorkPlan, list[Job]]:
    if (baselines or trace) and data.request.model.backend != "huggingface":
        raise NrlyError("unsupported_operation", "model comparisons require a Hugging Face dial")
    comparisons = _comparisons(data) if baselines else []
    traces = _trace_jobs(root, data, strength, positions) if trace else []
    jobs = comparisons + traces
    names: list[ArmName] = []
    for job in traces:
        assert job.arm in ("original", "edited", "random-direction", "wrong-site")
        if job.arm not in names:
            names.append(job.arm)
    return WorkPlan(
        generation_runs=len(comparisons),
        generation_cases=sum(len(j.spec.cases) for j in comparisons),
        generation_token_ceiling=sum(
            len(j.spec.cases) * j.spec.generation.max_new_tokens for j in comparisons
        ),
        trace_runs=len(traces),
        diagnostic_forwards=sum(len(j.spec.cases) for j in traces),
        trace_positions=positions if trace else [],
        trace_arms=names,
        prompt_suffix=PROMPT_SUFFIX if baselines else None,
        comparison_max_new_tokens=comparisons[-1].spec.generation.max_new_tokens
        if baselines
        else None,
        wall_seconds_ceiling=sum(j.spec.budget.wall_seconds for j in jobs),
    ), jobs


def _validate_run(run: RunRecord, job: Job, data: Development) -> None:
    if run.status != "succeeded" or run.error is not None:
        code = run.error.code if run.error else run.status
        raise NrlyError("investigation_incomplete", f"{job.arm} run {run.id} ended with {code}")
    if (
        run.model_identity != data.reuse.identity
        or run.spec_digest != digest(job.spec)
        or run.spec != job.spec
        or [s.case_id for s in run.samples] != [c.id for c in job.spec.cases]
        or any(
            s.status != "completed" or s.error is not None or s.provenance != "huggingface"
            for s in run.samples
        )
    ):
        raise NrlyError("investigation_mismatch", "run differs from the planned comparison")


def _probe(position: int, pairs: list[tuple[ArmName, SampleResult]], length: int) -> Trace:
    before = pairs[0][1]
    baseline = before.diagnostics
    if pairs[0][0] != "original" or baseline is None or len(before.captures) != 1:
        raise NrlyError("trace_incomplete", "missing unedited observations")
    reference = before.captures[0].values
    probes = []
    for arm, sample in pairs:
        score = sample.diagnostics
        if (
            score is None
            or score.eos_probability is None
            or score.prompt_tokens != length
            or [t.token_id for t in score.tokens] != [t.token_id for t in baseline.tokens]
            or sample.finish_reason != "teacher_forced"
            or len(sample.captures) != 1
            or bool(sample.weight_changes) != (arm != "original")
        ):
            raise NrlyError("trace_incomplete", "inconsistent answer tokens or diagnostic evidence")
        capture = sample.captures[0]
        if (
            not reference
            or capture.token_positions != [length - 1]
            or capture.selection_shape != [1, 1, len(reference)]
            or len(capture.values) != len(reference)
        ):
            raise NrlyError("trace_incomplete", "need full prompt activations up to 4096 elements")
        probes.append(
            Probe(
                arm=arm,
                answer_logprob=score.sum_logprob,
                first_token_probability=math.exp(score.tokens[0].logprob),
                first_token_rank=score.tokens[0].rank,
                eos_after_answer=score.eos_probability,
                prompt_activation_delta_l2=math.dist(reference, capture.values),
                changed_elements=sum(c.changed_elements for c in sample.weight_changes),
            )
        )
    return Trace(
        position=position,
        answer_tokens=baseline.continuation_tokens,
        activation_width=len(reference),
        probes=probes,
    )


def run_investigation(
    root: Path,
    data: Development,
    behavior: Behavior,
    jobs: list[Job],
    model_cache: Path | None,
) -> tuple[list[Reference], list[Trace], list[Evidence]]:
    if not jobs:
        return [], [], []
    references: dict[ReferenceName, list[EvaluationReport]] = defaultdict(list)
    samples: dict[int, list[tuple[ArmName, SampleResult]]] = defaultdict(list)
    lengths: dict[int, int] = {}
    evidence = []
    with Runner(root, model_cache) as runner:
        for job in jobs:
            run = runner.wait(runner.submit(job.spec).id)
            _validate_run(run, job, data)
            evidence.append(
                Evidence(
                    arm=job.arm,
                    run_digest=digest(run),
                    spec_digest=run.spec_digest,
                    seed=job.spec.generation.seed,
                )
            )
            if job.arm in ("prompt", "generation"):
                report = evaluate_run(run, data.request.truncation)
                if not report.complete:
                    raise NrlyError(
                        "investigation_incomplete", f"{job.arm} produced unscored observations"
                    )
                references[job.arm].append(report)
            else:
                assert job.arm in ("original", "edited", "random-direction", "wrong-site")
                for position, sample in zip(job.positions, run.samples, strict=True):
                    samples[position].append((job.arm, sample))
                    lengths[position] = job.spec.captures[0].token_positions[0] + 1
    comparisons = [paired_reference(data, behavior, k, v) for k, v in references.items()]
    traces = [_probe(i, samples[i], lengths[i]) for i in sorted(samples)]
    return comparisons, traces, evidence
