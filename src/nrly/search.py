"""Behavioral screening on development data. No holdout or inference privileges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, model_validator

from nrly.behavior import _formatted
from nrly.contracts import CaseSpec, Contract, ExperimentSpec, NrlyError, digest
from nrly.evaluation import EvaluationReport
from nrly.investigation_runs import PROMPT_SUFFIX
from nrly.lever_app import DialRequest
from nrly.lever_contracts import DiscoveryRule, RecipeSpec
from nrly.study_contracts import ComparatorSpec, has_scoring_contract

type Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Method = Literal["original", "prompt", "edit", "random-direction"]
type PromptScope = Literal["all", "multiple_choice"]


def _key(case: CaseSpec) -> tuple[tuple[str, str], ...]:
    # A plain input and a one-turn user message render the same way.
    return tuple((m.role, m.content.strip()) for m in case.messages) or (
        ("user", (case.input or "").strip()),
    )


class SearchRequest(Contract):
    schema_version: Literal["nrly-search-request/1"] = "nrly-search-request/1"
    recipe: RecipeSpec
    dial: DialRequest
    validation: list[CaseSpec] = Field(min_length=4, max_length=10000)
    prompt_suffix: str = Field(default=PROMPT_SUFFIX, min_length=1, max_length=4096)
    prompt_scope: PromptScope = Field(default="all", exclude_if=lambda scope: scope == "all")
    allow_formatter: bool = Field(default=True, strict=True)

    def prompted(self, cases: list[CaseSpec]) -> list[CaseSpec]:
        # Route only on task metadata available at serving time. Never use
        # expected answers, target/regression roles or development splits.
        instruction = ComparatorSpec(
            name="search-prompt",
            kind="prompt",
            suffix=self.prompt_suffix,
        )
        if self.prompt_scope == "all":
            return instruction.transform_cases(cases)
        choices = [c for c in cases if c.adapter and c.adapter.kind == "multiple_choice"]
        if not choices:
            raise ValueError("the scoped prompt needs multiple-choice tasks in both splits")
        modified = {c.id: c for c in instruction.transform_cases(choices)}
        return [modified.get(c.id, c) for c in cases]

    @model_validator(mode="after")
    def design(self) -> SearchRequest:
        d = self.dial
        if d.model.backend != "huggingface" or not d.model.local_files_only:
            raise ValueError("use an already cached Hugging Face checkpoint")
        if d.rule.schema_version != "nrly-inference/2":
            raise ValueError("new searches require the current inference rule")
        if d.generation.enable_thinking != self.recipe.enable_thinking:
            raise ValueError("use the same thinking setting for the recipe and dial")
        if not self.prompt_suffix.strip():
            raise ValueError("the prompt comparison must add an instruction")
        prompts = [*self.recipe.positive, *self.recipe.negative]
        if any(c.split != "discovery" for c in prompts):
            raise ValueError("the recipe requires discovery inputs")
        if len(prompts) * len(self.recipe.sites) > 4096:
            raise ValueError("limit the recipe to 4096 prompt/site pairs")
        if len(self.recipe.sites) * len(d.strengths) > 64:
            raise ValueError("limit the search to 64 site/strength pairs")
        if len(self.recipe.sites) * len(d.cases) * len(d.strengths) * len(d.seeds) > 50000:
            raise ValueError("limit the search to 50000 case executions")
        ids = {c.id for c in prompts}
        seen = {_key(c) for c in prompts}
        if len(seen) != len(prompts):
            raise ValueError("overlapping prompt within the contrast recipe")
        for split, cases in (("discovery", d.cases), ("validation", self.validation)):
            if any(
                c.split != split or c.continuation is not None or not has_scoring_contract(c)
                for c in cases
            ):
                raise ValueError(f"expected scored {split} generation cases")
            if any(sum(c.role == role for c in cases) < 2 for role in ("target", "regression")):
                raise ValueError("include at least two cases per role in each split")
            if ids.intersection(c.id for c in cases):
                raise ValueError("use different case IDs across the recipe and splits")
            ids.update(c.id for c in cases)
            if d.generation.max_new_tokens * len(cases) > d.budget.max_output_tokens:
                raise ValueError("the token budget must cover every case in a run")
            for prompted, group in ((False, cases), (True, self.prompted(cases))):
                ExperimentSpec(
                    schema_version="0.3",
                    name="search admission",
                    model=d.model,
                    cases=group,
                    generation=d.generation,
                    budget=d.budget,
                )
                for original, item in zip(cases, group, strict=True):
                    if prompted and item == original:
                        continue
                    key = _key(item)
                    if key in seen:
                        raise ValueError("overlapping prompt in recipe, search or validation")
                    seen.add(key)
        if d.generation.temperature == 0 and len(d.seeds) > 1:
            raise ValueError("use a single seed for greedy decoding")
        # Check the aggregate limits at admission, before loading any weights.
        plan_search(self)
        return self


class SearchPlan(Contract):
    request_digest: Hash
    rule: DiscoveryRule
    prompt_scope: PromptScope = Field(default="all", exclude_if=lambda scope: scope == "all")
    allow_formatter: bool
    seeds: list[Annotated[int, Field(ge=0, le=2**32 - 1)]] = Field(min_length=1, max_length=32)
    discovery_cases: int = Field(ge=4, le=10000)
    validation_cases: int = Field(ge=4, le=10000)
    sites: int = Field(ge=1, le=64)
    strengths: list[Annotated[float, Field(ge=-16, le=16)]] = Field(min_length=1, max_length=32)
    contrast_forwards: int = Field(ge=8, le=4096)
    discovery_runs: int = Field(gt=0, le=128)
    validation_runs: int = Field(gt=0, le=128)
    generation_runs: int = Field(gt=0, le=128)
    case_executions: int = Field(gt=0, le=50000)
    generation_token_ceiling: int = Field(gt=0)
    generation_wall_limit_seconds: float = Field(gt=0)
    scope: Literal["development_only"] = "development_only"

    @model_validator(mode="after")
    def totals(self) -> SearchPlan:
        n = len(self.seeds)
        if (
            len(set(self.seeds)) != n
            or len(set(self.strengths)) != len(self.strengths)
            or (0 in self.strengths)
        ):
            raise ValueError("invalid search seeds or strengths")
        if (
            self.sites * len(self.strengths) > 64
            or self.sites * self.contrast_forwards > 4096
            or self.discovery_runs != (2 + self.sites * len(self.strengths)) * n
            or self.validation_runs != (4 + int(self.sites > 1)) * n
            or self.generation_runs != self.discovery_runs + self.validation_runs
            or self.case_executions
            != self.discovery_runs * self.discovery_cases
            + self.validation_runs * self.validation_cases
            or self.generation_token_ceiling % self.case_executions
        ):
            raise ValueError("inconsistent search budget")
        return self


def plan_search(request: SearchRequest) -> SearchPlan:
    d = request.dial
    sites = len(request.recipe.sites)
    discovery = (2 + sites * len(d.strengths)) * len(d.seeds)
    # Original, prompt, frozen edit and random direction. Include the site
    # selected by activation separation at the same strength if different.
    validation = (4 + int(sites > 1)) * len(d.seeds)
    cases = discovery * len(d.cases) + validation * len(request.validation)
    return SearchPlan(
        rule=d.discovery,
        prompt_scope=request.prompt_scope,
        allow_formatter=uses_formatter(request),
        seeds=d.seeds,
        discovery_cases=len(d.cases),
        validation_cases=len(request.validation),
        request_digest=digest(request),
        sites=sites,
        strengths=d.strengths,
        contrast_forwards=len(request.recipe.positive) + len(request.recipe.negative),
        discovery_runs=discovery,
        validation_runs=validation,
        generation_runs=discovery + validation,
        case_executions=cases,
        generation_token_ceiling=cases * d.generation.max_new_tokens,
        generation_wall_limit_seconds=(discovery + validation) * d.budget.wall_seconds,
    )


def uses_formatter(request: SearchRequest) -> bool:
    return request.allow_formatter and any(
        c.adapter is not None and c.adapter.kind == "multiple_choice" for c in request.dial.cases
    )


class Strategy(Contract):
    method: Method
    parameter: str | None = Field(default=None, min_length=1, max_length=200)
    strength: float | None = Field(default=None, ge=-16, le=16)
    formatted: bool = False

    @model_validator(mode="after")
    def consistent(self) -> Strategy:
        intervention = self.method in ("edit", "random-direction")
        if (
            (self.parameter is not None) != intervention
            or (self.strength is not None) != intervention
            or self.strength == 0
        ):
            raise ValueError("only edits and controls have a site and strength")
        return self


class Result(Contract):
    strategy: Strategy
    target_passes: int = Field(ge=0)
    target_observations: int = Field(gt=0)
    regression_passes: int = Field(ge=0)
    regression_observations: int = Field(gt=0)
    newly_broken_cases: int = Field(ge=0)
    regression_cases: int = Field(gt=0)
    eligible: bool
    generated_tokens: int = Field(ge=0)
    truncated: int = Field(ge=0)


class Comparison(Contract):
    edit_only: int = Field(ge=0)
    alternative_only: int = Field(ge=0)
    both: int = Field(ge=0)
    neither: int = Field(ge=0)
    net_gain: float = Field(ge=-1, le=1)
    unique_edit_wins: int = Field(ge=0)
    unique_positions: list[int] = Field(max_length=12)


@dataclass(frozen=True)
class Arm:
    """Seed-major paired outcomes. The public result contains counts only."""

    result: Result
    targets: tuple[bool, ...]
    regressions: tuple[bool, ...]


def score_arm(
    strategy: Strategy,
    cases: list[CaseSpec],
    reports: list[EvaluationReport],
    generated: int,
    rule: DiscoveryRule,
    original: Arm | None,
) -> Arm:
    if not reports or any(
        not r.complete
        or len(r.cases) != len(cases)
        or any(
            row.outcome == "unscored" or row.case_id != case.id or row.role != case.role
            for case, row in zip(cases, r.cases, strict=True)
        )
        for r in reports
    ):
        raise NrlyError("search_incomplete", "search requires complete paired scores")
    targets: list[bool] = []
    regressions: list[bool] = []
    for report in reports:
        for case, row in zip(cases, report.cases, strict=True):
            passed = _formatted(case, row)[0] if strategy.formatted else row.outcome == "pass"
            (targets if case.role == "target" else regressions).append(passed)
    n = len(regressions) // len(reports)
    losses = set()
    if original is not None:
        for i, (before, after) in enumerate(zip(original.regressions, regressions, strict=True)):
            if before and not after:
                losses.add(i % n)
    result = Result(
        strategy=strategy,
        target_passes=sum(targets),
        target_observations=len(targets),
        regression_passes=sum(regressions),
        regression_observations=len(regressions),
        newly_broken_cases=len(losses),
        regression_cases=n,
        eligible=len(losses) / n <= rule.maximum_new_failure_rate,
        generated_tokens=generated,
        truncated=sum(row.finished is False for r in reports for row in r.cases),
    )
    return Arm(result, tuple(targets), tuple(regressions))


def rank(r: Result) -> tuple[int, int, int, int, int, int, float]:
    """Never trade a violated loss cap for more passes. Ties favor simplicity."""
    return (
        int(r.eligible),
        0 if r.eligible else -r.newly_broken_cases,
        r.target_passes,
        -r.newly_broken_cases,
        int(r.strategy.method == "original"),
        int(not r.strategy.formatted),
        -abs(r.strategy.strength or 0),
    )


def best(arms: list[Arm]) -> Arm:
    return max(arms, key=lambda arm: rank(arm.result))


def compare(
    edit: Arm,
    alternative: Arm,
    simpler: list[Arm],
    cases: list[CaseSpec],
) -> Comparison:
    positions = [i + 1 for i, c in enumerate(cases) if c.role == "target"]
    pairs = list(zip(edit.targets, alternative.targets, strict=True))
    rescued = [
        positions[i % len(positions)]
        for i, (won, _) in enumerate(pairs)
        if won and not any(arm.targets[i] for arm in simpler)
    ]
    return Comparison(
        edit_only=pairs.count((True, False)),
        alternative_only=pairs.count((False, True)),
        both=pairs.count((True, True)),
        neither=pairs.count((False, False)),
        net_gain=(sum(edit.targets) - sum(alternative.targets)) / len(pairs),
        unique_edit_wins=len(rescued),
        unique_positions=list(dict.fromkeys(rescued))[:12],
    )


class Selection(Contract):
    request_digest: Hash
    runtime_fingerprint: Hash
    activation_site: str = Field(min_length=1, max_length=200)
    edit: Strategy
    alternative: Strategy
    discovery: list[Result] = Field(min_length=3, max_length=132)
    paired: Comparison
    discovery_runs: list[Hash] = Field(max_length=128)
    dial_entries: dict[str, Hash] = Field(max_length=64)


class SearchResult(Contract):
    schema_version: Literal["nrly-search/1"] = "nrly-search/1"
    evidence: Literal["exploratory_development"] = "exploratory_development"
    plan: SearchPlan
    selection: Selection
    selection_digest: Hash
    validation: list[Result] = Field(min_length=4, max_length=10)
    paired: Comparison
    validation_runs: list[Hash] = Field(max_length=128)
    advice: Literal["test_edit", "test_alternative", "keep_original"]
    reasons: list[str] = Field(min_length=1, max_length=8)
    interpretation: str = Field(
        default=(
            "One edit and one alternative were frozen before validation. These are development "
            "observations, not a held-out verdict. Repeated seeds share cases."
        ),
        max_length=300,
    )

    @model_validator(mode="after")
    def consistent(self) -> SearchResult:
        p, s = self.plan, self.selection
        if s.request_digest != p.request_digest or self.selection_digest != digest(s):
            raise ValueError("selection differs from the frozen search")
        if (
            len(s.dial_entries) != p.sites
            or len(set(s.dial_entries.values())) != p.sites
            or s.activation_site not in s.dial_entries
            or s.edit.method != "edit"
            or s.edit.parameter not in s.dial_entries
            or s.edit.strength not in p.strengths
            or s.alternative.method not in ("original", "prompt")
        ):
            raise ValueError("invalid search selection")
        references = [Strategy(method="original"), Strategy(method="prompt")]
        # JSON object keys may be sorted. The discovery rows preserve recipe order.
        params = list(
            dict.fromkeys(r.strategy.parameter for r in s.discovery if r.strategy.method == "edit")
        )
        if set(params) != set(s.dial_entries):
            raise ValueError("site list differs from the recorded dials")
        discovery = [
            *references,
            *(
                Strategy(method="edit", parameter=param, strength=a)
                for param in params
                for a in sorted(p.strengths)
            ),
        ]
        validation = validation_strategies(s)
        hashes = [*s.discovery_runs, *self.validation_runs]
        if (
            len(set(hashes)) != len(hashes)
            or len(s.discovery_runs) != p.discovery_runs
            or (len(self.validation_runs) != len(validation) * len(p.seeds))
        ):
            raise ValueError("inconsistent run counts")
        _check_rows(p, s, s.discovery, discovery, s.paired, p.discovery_cases)
        _check_rows(p, s, self.validation, validation, self.paired, p.validation_cases)
        for choice in (s.edit, s.alternative):
            options = [
                r for r in s.discovery if (r.strategy.method == "edit") == (choice == s.edit)
            ]
            if max(options, key=rank).strategy != choice:
                raise ValueError("selection did not follow the discovery ranking")
        if decide(s, self.validation, self.paired, p.rule) != (self.advice, self.reasons):
            raise ValueError("advice differs from recorded results")
        return self


def validation_strategies(choice: Selection) -> list[Strategy]:
    raw = choice.edit.model_copy(update={"formatted": False})
    strategies = [
        Strategy(method="original"),
        Strategy(method="prompt"),
        raw,
        raw.model_copy(update={"method": "random-direction"}),
    ]
    if raw.parameter != choice.activation_site:
        strategies.append(raw.model_copy(update={"parameter": choice.activation_site}))
    return strategies


def _check_rows(
    plan: SearchPlan,
    s: Selection,
    rows: list[Result],
    strategies: list[Strategy],
    pairs: Comparison,
    cases: int,
) -> None:
    formats = [False, True] if plan.allow_formatter else [False]
    if [r.strategy for r in rows] != [
        strategy.model_copy(update={"formatted": fmt}) for strategy in strategies for fmt in formats
    ]:
        raise ValueError("missing, reordered or unexpected search measurements")
    n = len(plan.seeds)
    base = rows[0]
    if base.newly_broken_cases or not 2 <= base.regression_cases <= cases - 2:
        raise ValueError("invalid original measurements")
    for i, r in enumerate(rows):
        losses = r.newly_broken_cases
        if (
            r.regression_cases != base.regression_cases
            or r.regression_observations != n * r.regression_cases
            or r.target_observations != n * (cases - r.regression_cases)
            or r.target_passes > r.target_observations
            or r.regression_passes > r.regression_observations
            or losses
            > min(
                r.regression_cases,
                base.regression_passes,
                r.regression_observations - r.regression_passes,
            )
            or base.regression_passes - r.regression_passes > n * losses
            or r.eligible != (losses / r.regression_cases <= plan.rule.maximum_new_failure_rate)
            or r.generated_tokens
            > cases * n * (plan.generation_token_ceiling // plan.case_executions)
            or r.truncated > cases * n
            or (
                r.strategy.formatted
                and (
                    r.generated_tokens != rows[i - 1].generated_tokens
                    or r.truncated != rows[i - 1].truncated
                )
            )
        ):
            raise ValueError("inconsistent search measurement")
    edit = lookup(rows, s.edit)
    other = lookup(rows, s.alternative)
    positions = pairs.unique_positions
    if (
        pairs.both + pairs.edit_only != edit.target_passes
        or pairs.both + pairs.alternative_only != other.target_passes
        or pairs.both + pairs.edit_only + pairs.alternative_only + pairs.neither
        != edit.target_observations
        or pairs.net_gain != (pairs.edit_only - pairs.alternative_only) / edit.target_observations
        or pairs.unique_edit_wins > pairs.edit_only
        or len(positions) > pairs.unique_edit_wins
        or len(positions) != len(set(positions))
        or any(i < 1 or i > cases for i in positions)
        or (len(positions) < 12 and len(positions) * n < pairs.unique_edit_wins)
    ):
        raise ValueError("inconsistent paired comparison")


def lookup(rows: list[Result], strategy: Strategy) -> Result:
    for row in rows:
        if row.strategy == strategy:
            return row
    raise ValueError("missing search strategy")


def decide(
    selection: Selection,
    validation: list[Result],
    paired: Comparison,
    rule: DiscoveryRule,
) -> tuple[Literal["test_edit", "test_alternative", "keep_original"], list[str]]:
    reasons = []
    fallback = selection.alternative.method != "original" or selection.alternative.formatted
    for stage, rows, comparison in (
        ("Discovery", selection.discovery, selection.paired),
        ("Validation", validation, paired),
    ):
        edit = lookup(rows, selection.edit)
        alternative = lookup(rows, selection.alternative)
        original = lookup(rows, Strategy(method="original"))
        if original.regression_passes == 0:
            fallback = False
            reasons.append(f"{stage} had no passing regressions to protect.")

        def gain(row: Result, base: Result = original) -> float:
            return (row.target_passes - base.target_passes) / row.target_observations

        if not edit.eligible:
            reasons.append(f"{stage} exceeded the edit's regression limit.")
        if min(gain(edit), comparison.net_gain) < rule.minimum_target_gain:
            reasons.append(f"{stage} did not show the required edit gain over both references.")
        if not alternative.eligible or gain(alternative) < rule.minimum_target_gain:
            fallback = False
    control = lookup(validation, selection.edit.model_copy(update={"method": "random-direction"}))
    candidate = lookup(validation, selection.edit)
    if (candidate.target_passes - control.target_passes) / candidate.target_observations < (
        rule.minimum_target_gain
    ):
        reasons.append("The validation edit did not clear the gain floor over its random control.")
    if not reasons:
        return "test_edit", [
            "The edit cleared both comparisons and the random control. "
            "Plan a registered study on independent examples."
        ]
    if fallback:
        reasons.append("The frozen simpler option met the gain and loss limits on both splits.")
        return "test_alternative", reasons
    reasons.append("No challenger cleared all research requirements. Retain the original.")
    return "keep_original", reasons
