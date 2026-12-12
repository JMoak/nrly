"""Read-only work estimates for lever operations; never load a model or expose cases."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field

from nrly.contracts import (
    CaseSpec,
    Contract,
    ExperimentSpec,
    ModelSpec,
    NrlyError,
    PortableBase,
    digest,
)
from nrly.evaluation.statistics import bounded_mean_interval
from nrly.lever_app import DialRequest, RefereeRequest, _plan, _study_budget, lever_map
from nrly.study_contracts import has_inference_cases, has_scoring_contract


class RegressionPrecision(Contract):
    cases: int = Field(ge=2)
    margin: float = Field(ge=0, le=0.5)
    unchanged_lower_bound: float = Field(ge=-1, le=0)
    minimum_unchanged_cases: int | None = Field(default=None, ge=2)
    interpretation: str = (
        "Assumes every observed paired regression difference is zero. This is a precision "
        "illustration, not predicted power or a recommendation to extend a study after looking."
    )


class LeverExecutionPlan(Contract):
    schema_version: Literal["nrly-lever-execution-plan/1"] = "nrly-lever-execution-plan/1"
    entry_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    stage: Literal["exploration", "confirmation"]
    generation_runs: int = Field(ge=1)
    identity_checks: Literal[1] = 1
    case_executions: int = Field(ge=1)
    development_cases: int = Field(ge=1)
    holdout_cases: int = Field(ge=0)
    seeds: int = Field(ge=1)
    generation_token_ceiling: int = Field(ge=1)
    allocated_output_token_budget: int = Field(ge=1)
    generation_wall_limit_seconds: float = Field(gt=0)
    regression_precision: RegressionPrecision | None = None
    notes: list[str] = Field(max_length=12)
    validation_scope: Literal["static_work_estimate"] = "static_work_estimate"
    execution_checks: str = (
        "Model availability, exact loaded weights, runtime binding and final study admission "
        "are checked during execution. No model was loaded and no holdout was sealed. "
        "Token and time ceilings are budgets, not runtime predictions."
    )


def _check_model(model: ModelSpec, base: PortableBase) -> None:
    if (model.backend, model.model_id, model.revision, model.dtype) != (
        base.backend,
        base.model_id,
        base.revision,
        base.dtype.removeprefix("torch."),
    ):
        raise NrlyError(
            "base_mismatch", "the requested model does not match the lever's pinned model"
        )


def plan_dial(root: Path, entry_id: str, request: DialRequest) -> LeverExecutionPlan:
    levers = lever_map(root)
    entry = levers.get(entry_id)
    _check_model(request.model, entry.base)
    if entry.verdict is not None:
        raise NrlyError("lever_refereed", "a refereed lever keeps the edit that was refereed")
    _plan(root, levers, entry)
    for seed in request.seeds:
        ExperimentSpec(
            schema_version="0.3",
            name="dial work estimate",
            model=request.model,
            cases=request.cases,
            generation=request.generation.model_copy(update={"seed": seed}),
            budget=request.budget,
        )
    if not all(has_scoring_contract(case) for case in request.cases):
        raise NrlyError("invalid_request", "development cases need scoring expectations")
    runs = (1 + len(request.strengths)) * len(request.seeds)
    cases = len(request.cases)
    notes = [
        "The dial suggests a development candidate from observed gains and newly broken cases. "
        "It does not require confirmation-level significance and cannot establish model quality.",
        "Repeated seeds reuse cases; they do not create additional independent examples.",
    ]
    if request.generation.temperature == 0 and len(request.seeds) > 1:
        notes.append(
            "Greedy decoding may repeat the same outputs across seeds; start with one seed."
        )
    if cases * request.generation.max_new_tokens > request.budget.max_output_tokens:
        notes.append(
            "The per-run token budget is below the generation ceiling; long outputs may exhaust it."
        )
    return LeverExecutionPlan(
        entry_id=entry.id,
        request_digest=digest(request),
        stage="exploration",
        generation_runs=runs,
        case_executions=runs * cases,
        development_cases=cases,
        holdout_cases=0,
        seeds=len(request.seeds),
        generation_token_ceiling=runs * cases * request.generation.max_new_tokens,
        allocated_output_token_budget=runs * request.budget.max_output_tokens,
        generation_wall_limit_seconds=runs * request.budget.wall_seconds,
        notes=notes,
    )


def plan_referee(
    root: Path,
    entry_id: str,
    request: RefereeRequest,
    holdout: Sequence[CaseSpec],
    *,
    replication: bool = False,
) -> LeverExecutionPlan:
    levers = lever_map(root)
    entry = levers.get(entry_id)
    _check_model(request.model, entry.base)
    if not entry.operations or entry.strength is None:
        raise NrlyError("lever_unnominated", "run the dial first; no strength is nominated")
    if replication != (entry.verdict is not None):
        raise NrlyError("invalid_request", "use replication only for an already refereed entry")
    plan = _plan(root, levers, entry)
    controls = sorted(plan.controls) if request.controls is None else request.controls
    if len(set(controls)) != len(controls) or any(name not in plan.controls for name in controls):
        raise NrlyError("unknown_control", "controls must be distinct planned names")
    development = request.development_cases
    sealed = list(holdout)
    if not has_inference_cases(development) or not has_inference_cases(sealed):
        raise NrlyError("invalid_request", "confirmation needs six cases per role in each split")
    if any(case.split == "test" for case in development) or any(
        case.split != "test" for case in sealed
    ):
        raise NrlyError(
            "invalid_holdout", "use development cases and a separate test-split holdout"
        )
    if not all(has_scoring_contract(case) for case in [*development, *sealed]):
        raise NrlyError("invalid_request", "confirmation cases need scoring expectations")
    for cases in (development, sealed):
        for comparator in [None, *request.comparators]:
            ExperimentSpec(
                schema_version="0.3",
                name="confirmation work estimate",
                model=comparator.model if comparator and comparator.model else request.model,
                cases=comparator.transform_cases(cases) if comparator else cases,
                generation=(
                    comparator.generation
                    if comparator and comparator.generation
                    else request.generation
                ),
                budget=request.run_budget,
            )
    seeds = len(request.seeds) if request.seeds is not None else 1
    arms = 3 + len(controls) + len(request.comparators)
    cases_count = len(development) + len(sealed)
    budget = _study_budget(arms * seeds, cases_count, request.run_budget)
    notes = [
        "Includes one development attempt and its reserved held-out confirmation, assuming "
        "both complete. Early execution failures can reduce the actual work.",
        "Repeated seeds do not multiply independent case counts. Specify the sample size "
        "before execution; do not enlarge a fixed-sample study after seeing its result.",
    ]
    if not controls:
        notes.append("No matched control is selected; this cannot establish current lever support.")
    if replication:
        notes.append(
            "Current replication admission requires a new runtime; this estimate cannot verify it."
        )
    precision = None
    if request.inference.schema_version == "nrly-inference/1":
        notes.append(
            "Legacy bootstrap inference is retained for replay; "
            "it cannot establish current-policy support."
        )
    if request.inference.schema_version == "nrly-inference/2":
        n = sum(case.role == "regression" for case in sealed)
        alpha = request.inference.alpha / (2 * (arms - 1))
        margin = request.inference.regression_margin
        low, _ = bounded_mean_interval(0, 0, n, alpha=alpha)
        minimum = None if margin == 0 else math.ceil(1 + 14 * math.log(4 / alpha) / (3 * margin))
        precision = RegressionPrecision(
            cases=n,
            margin=margin,
            unchanged_lower_bound=low,
            minimum_unchanged_cases=minimum,
        )
        if low < -margin:
            notes.append(
                "Even unchanged regression outcomes would leave the declared tolerance unresolved "
                "under this rule and sample size. Review the design before spending compute."
            )
    tokens_per_case = (3 + len(controls)) * request.generation.max_new_tokens + sum(
        (item.generation or request.generation).max_new_tokens for item in request.comparators
    )
    return LeverExecutionPlan(
        entry_id=entry.id,
        request_digest=digest(request),
        stage="confirmation",
        generation_runs=arms * seeds * 2,
        case_executions=arms * seeds * cases_count,
        development_cases=len(development),
        holdout_cases=len(sealed),
        seeds=seeds,
        generation_token_ceiling=seeds * cases_count * tokens_per_case,
        allocated_output_token_budget=budget.max_output_tokens,
        generation_wall_limit_seconds=budget.max_wall_seconds,
        regression_precision=precision,
        notes=notes,
    )
