"""Investigate one measured intervention without changing the lever or its evidence."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean
from typing import Annotated, Literal

from pydantic import Field, StrictInt, model_validator

from nrly.behavior import Behavior, inspect_behavior
from nrly.contracts import Contract, NrlyError, digest
from nrly.dial_influence import verified_development
from nrly.investigation_runs import (
    Evidence,
    Reference,
    Trace,
    WorkPlan,
    plan_runs,
    run_investigation,
)


class InvestigationRequest(Contract):
    """Reusable case and strength selection. Execution and disclosure require separate flags."""

    entry_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    strength: float | None = Field(default=None, ge=-16, le=16)
    positions: list[Annotated[StrictInt, Field(ge=1, le=10000)]] = Field(
        default_factory=list, max_length=12
    )

    @model_validator(mode="after")
    def distinct(self) -> InvestigationRequest:
        if self.strength == 0 or len(set(self.positions)) != len(self.positions):
            raise ValueError("choose a nonzero strength and distinct case positions")
        return self


class Investigation(Contract):
    schema_version: Literal["nrly-investigation/1"] = "nrly-investigation/1"
    evidence: Literal["exploratory_development"] = "exploratory_development"
    scope: Literal["engineering_fixture", "real_model"]
    entry_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    dial_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    parameters: list[str] = Field(min_length=1, max_length=8)
    strength: float
    recorded_nomination: float | None
    seeds: list[int] = Field(min_length=1, max_length=32)
    max_new_tokens: int
    behavior: Behavior
    work: WorkPlan
    baselines: list[Reference] = Field(max_length=2)
    traces: list[Trace] = Field(max_length=12)
    runs: list[Evidence] = Field(max_length=112)
    next_steps: list[str]
    interpretation: str = (
        "Counts are paired development observations across cases and seeds. The formatter "
        "is a separate output transformation. Reference loss is a literal text check. "
        "Traces measure raw probabilities under a supplied answer, never generated accuracy. "
        "No holdout or change to the recorded scores or nomination."
    )

    @model_validator(mode="after")
    def aligned(self) -> Investigation:
        data = self.behavior
        strengths = [arm.strength for arm in data.arms]
        if (
            strengths[0] is not None
            or len(set(strengths)) != len(strengths)
            or self.strength not in strengths[1:]
            or self.recorded_nomination not in strengths
            or len(self.seeds) != len(set(self.seeds))
            or not data.observations
            or data.preview_omitted + len(data.observations)
            != data.target_observations + data.regression_observations
            or any(o.seed not in self.seeds for o in data.observations)
        ):
            raise ValueError("selection and preview must match the measured arms")
        preview = [(o.position, o.seed, o.answers is not None) for o in data.observations]
        for reference in self.baselines:
            if [(o.position, o.seed, o.output is not None) for o in reference.outcomes] != preview:
                raise ValueError("baseline preview differs in case, seed or disclosure")
        if (
            len(self.runs) != self.work.generation_runs + self.work.trace_runs
            or len(self.baselines) * len(self.seeds) != self.work.generation_runs
            or sorted(t.position for t in self.traces) != sorted(self.work.trace_positions)
            or any([p.arm for p in t.probes] != self.work.trace_arms for t in self.traces)
            or sum(len(t.probes) for t in self.traces) != self.work.diagnostic_forwards
            or (self.traces and self.work.trace_arms[:2] != ["original", "edited"])
            or (self.baselines and [b.method for b in self.baselines] != ["prompt", "generation"])
        ):
            raise ValueError("investigation evidence differs from its execution plan")
        return self


class TraceSummary(Contract):
    positions: list[int]
    top_rank_before_and_after: int
    higher_stop_probability: int
    mean_answer_probability: dict[str, float]
    mean_stop_probability: dict[str, float]


def summarize_traces(result: Investigation) -> TraceSummary | None:
    """Describe single-token target wins, counting each probed position only once."""
    gains = {
        r.position
        for r in result.behavior.observations
        if r.role == "target" and r.after_passed and not r.before_passed
    }
    rows = [t for t in result.traces if t.position in gains and t.answer_tokens == 1]
    if not rows:
        return None
    arms = result.work.trace_arms
    return TraceSummary(
        positions=[r.position for r in rows],
        top_rank_before_and_after=sum(
            r.probes[0].first_token_rank == r.probes[1].first_token_rank == 1 for r in rows
        ),
        higher_stop_probability=sum(
            r.probes[1].eos_after_answer > r.probes[0].eos_after_answer for r in rows
        ),
        mean_answer_probability={
            arm: fmean(t.probes[i].first_token_probability for t in rows)
            for i, arm in enumerate(arms)
        },
        mean_stop_probability={
            arm: fmean(t.probes[i].eos_after_answer for t in rows) for i, arm in enumerate(arms)
        },
    )


def _advice(behavior: Behavior, baselines: list[Reference], traces: list[Trace]) -> list[str]:
    steps = []
    if behavior.reference_losses:
        steps.append("Review cases where the expected text disappeared despite two failing scores.")
    if behavior.format_recoveries:
        steps.append("Compare exact format and answer choice separately on new examples.")
    if behavior.persistent_target_truncations:
        steps.append(
            "Check if a larger token budget resolves persistent truncations."
            if not baselines
            else "Inspect the longer answers for persistent failures before tuning the edit."
        )
    if not baselines:
        steps.append("Use --baselines --dry-run to price a stricter prompt and more tokens.")
    if not traces and behavior.trace_candidates:
        steps.append("Use --trace --dry-run to preview answer and stopping probes.")
    if traces:
        steps.append(
            "Repeat the pattern on new cases. A selected trace cannot establish a mechanism."
        )
    return steps or ["Check the same intervention on fresh development cases."]


def investigate(
    root: Path,
    request: InvestigationRequest,
    *,
    baselines: bool = False,
    trace: bool = False,
    dry_run: bool = False,
    show_answers: bool = False,
    model_cache: Path | None = None,
) -> Investigation | WorkPlan:
    data = verified_development(root, request.entry_id, retain_answers=True)
    strength = request.strength if request.strength is not None else data.dial.nominated
    if strength is None:
        raise NrlyError("lever_unnominated", "Choose a measured --strength for this dial.")
    if any(p > data.dial.cases for p in request.positions):
        raise NrlyError("invalid_request", f"Choose --case positions from 1 to {data.dial.cases}.")
    behavior = inspect_behavior(data, strength, request.positions, show_answers=show_answers)
    work, jobs = plan_runs(
        root,
        data,
        strength,
        baselines=baselines,
        trace=trace,
        positions=request.positions or behavior.trace_candidates,
    )
    if dry_run:
        return work
    references, traces, runs = run_investigation(root, data, behavior, jobs, model_cache)
    return Investigation(
        scope=data.baseline[0].scope,
        entry_id=request.entry_id,
        dial_digest=digest(data.dial),
        runtime_fingerprint=data.dial.runtime_fingerprint,
        parameters=[s.parameter for s in data.entry.sites],
        strength=strength,
        recorded_nomination=data.dial.nominated,
        seeds=data.dial.seeds,
        max_new_tokens=data.request.generation.max_new_tokens,
        behavior=behavior,
        work=work,
        baselines=references,
        traces=traces,
        runs=runs,
        next_steps=_advice(behavior, references, traces),
    )
