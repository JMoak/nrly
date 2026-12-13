"""Read-only diagnostics over paired, fully scored development observations."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field

from nrly.contracts import CaseSpec, Contract, NrlyError
from nrly.dial_influence import Development
from nrly.evaluation import CaseEvaluation, EvaluationReport
from nrly.evaluation.adapters import score_adapter

type Role = Literal["target", "regression"]
type Signal = Literal[
    "recovered_format",
    "new_pass",
    "new_failure",
    "reference_lost",
    "both_truncated",
    "changed_failure",
    "changed_pass",
    "unchanged",
]


class Score(Contract):
    target_passes: int = Field(ge=0)
    regression_passes: int = Field(ge=0)
    broken_regressions: int = Field(ge=0)
    target_truncations: int = Field(ge=0)
    regression_truncations: int = Field(ge=0)


class Arm(Contract):
    strength: float | None
    strict: Score
    formatted: Score
    formatted_answers: int = Field(ge=0)
    # Equal totals need not mean equal cases. Count every differing pass/fail pair.
    formatted_target_disagreements: int = Field(ge=0)


class AnswerPreview(Contract):
    before: str = Field(max_length=512)
    after: str = Field(max_length=512)
    expected: str | None = Field(max_length=512)
    clipped: bool


class Observation(Contract):
    position: int = Field(ge=1, le=10000)
    seed: int = Field(ge=0, le=2**32 - 1)
    role: Role
    signal: Signal
    before_passed: bool
    after_passed: bool
    before_truncated: bool
    after_truncated: bool
    output_changed: bool
    answers: AnswerPreview | None = Field(default=None, exclude_if=lambda v: v is None)


class Behavior(Contract):
    target_observations: int = Field(ge=1)
    regression_observations: int = Field(ge=1)
    choice_observations: int = Field(ge=0)
    target_gains: int = Field(ge=0)
    target_losses: int = Field(ge=0)
    format_recoveries: int = Field(ge=0)
    reference_losses: int = Field(ge=0)
    persistent_target_truncations: int = Field(ge=0)
    changed_failures: int = Field(ge=0)
    arms: list[Arm] = Field(min_length=2, max_length=33)
    observations: list[Observation] = Field(max_length=384)
    preview_omitted: int = Field(ge=0)
    trace_candidates: list[int] = Field(max_length=12)


def format_choice(case: CaseSpec, output: str) -> str:
    """Copy a unique echoed option's label. Never consult the expected answer."""
    adapter = case.adapter
    if adapter is None or adapter.kind != "multiple_choice":
        return output
    if case.messages and case.messages[-1].role != "user":
        return output
    prompt = case.messages[-1].content if case.messages else case.input or ""
    text = output.strip()
    if text in adapter.choices:
        return output
    label, separator, value = text.partition(") ")
    if not separator or label not in adapter.choices or not value.strip():
        return output
    # A fragment, repeated option, explanation or conflicting label is ambiguous.
    matches = [
        line.strip() for line in prompt.splitlines() if line.strip().startswith(label + ") ")
    ]
    return label if matches == [text] else output


def _formatted(case: CaseSpec, row: CaseEvaluation) -> tuple[bool, bool]:
    if row.outcome == "unscored" or row.output is None:
        raise NrlyError("incomplete_measurement", "expected complete development outputs")
    if row.finished is False:
        return False, False
    formatted = format_choice(case, row.output)
    if formatted == row.output:
        return row.outcome == "pass", False
    return score_adapter(case, formatted)[0] is True, True


def _contains(text: str, reference: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(reference) + r"(?!\w)", text))


def _signal(
    case: CaseSpec, before: CaseEvaluation, after: CaseEvaluation, recoverable: bool
) -> Signal:
    if before.outcome != after.outcome:
        if after.outcome == "fail":
            return "new_failure"
        return "recovered_format" if recoverable else "new_pass"
    if before.finished is False and after.finished is False:
        return "both_truncated"
    if before.output == after.output and before.finished == after.finished:
        return "unchanged"
    if before.outcome == "pass":
        return "changed_pass"
    expected = (case.expected or "").strip()
    if (
        case.adapter is None
        and case.scorer == "exact"
        and 0 < len(expected) <= 256
        and before.finished is not False
        and after.finished is not False
        and _contains(before.output or "", expected)
        and not _contains(after.output or "", expected)
    ):
        return "reference_lost"
    return "changed_failure"


def _preview(row: Observation, data: Development, strength: float) -> Observation:
    index = data.dial.seeds.index(row.seed)
    previous = data.baseline[index].cases[row.position - 1]
    current = data.points[strength][1][index].cases[row.position - 1]
    texts = (previous.output or "", current.output or "", previous.expected or "")
    answers = AnswerPreview(
        before=texts[0][:512],
        after=texts[1][:512],
        expected=previous.expected[:512] if previous.expected is not None else None,
        clipped=any(len(s) > 512 for s in texts),
    )
    return row.model_copy(update={"answers": answers})


def _score(rows: list[CaseEvaluation], passes: list[bool], original: list[bool]) -> Score:
    targets = [i for i, r in enumerate(rows) if r.role == "target"]
    regressions = [i for i, r in enumerate(rows) if r.role == "regression"]
    return Score(
        target_passes=sum(passes[i] for i in targets),
        regression_passes=sum(passes[i] for i in regressions),
        broken_regressions=sum(original[i] and not passes[i] for i in regressions),
        target_truncations=sum(rows[i].finished is False for i in targets),
        regression_truncations=sum(rows[i].finished is False for i in regressions),
    )


def compare_reference(data: Development, reports: list[EvaluationReport]) -> Score:
    """A fresh comparator uses the original strict outcomes as its paired reference."""
    original = [r for report in data.baseline for r in report.cases]
    rows = [r for report in reports for r in report.cases]
    if not all(report.complete for report in reports) or [(r.case_id, r.role) for r in rows] != [
        (r.case_id, r.role) for r in original
    ]:
        raise NrlyError("investigation_incomplete", "comparator lacks complete paired outcomes")
    return _score(
        rows, [r.outcome == "pass" for r in rows], [r.outcome == "pass" for r in original]
    )


def inspect_behavior(
    data: Development, strength: float, positions: list[int], *, show_answers: bool
) -> Behavior:
    """Each row is one case and seed. Positions filter the preview only."""
    if strength not in data.points:
        raise NrlyError("invalid_request", "choose a measured strength on this development dial")
    seeds = data.dial.seeds
    cases = data.request.cases * len(seeds)
    baseline = [r for report in data.baseline for r in report.cases]
    original = [r.outcome == "pass" for r in baseline]
    arms: list[Arm] = []
    observations: list[Observation] = []
    original_formatted: list[bool] = []
    for arm, reports in [(None, data.baseline), *((s, p[1]) for s, p in data.points.items())]:
        rows = [r for report in reports for r in report.cases]
        formatted = [_formatted(c, r) for c, r in zip(cases, rows, strict=True)]
        passes = [p for p, _ in formatted]
        if arm is None:
            original_formatted = passes
        arms.append(
            Arm(
                strength=arm,
                strict=_score(rows, [r.outcome == "pass" for r in rows], original),
                formatted=_score(rows, passes, original),
                formatted_answers=sum(changed for _, changed in formatted),
                formatted_target_disagreements=sum(
                    passes[i] != original_formatted[i]
                    for i, case in enumerate(cases)
                    if case.role == "target"
                ),
            )
        )
        if arm != strength:
            continue
        for i, (case, before, after) in enumerate(zip(cases, baseline, rows, strict=True)):
            block, index = divmod(i, data.dial.cases)
            observations.append(
                Observation(
                    position=index + 1,
                    seed=seeds[block],
                    role=case.role,
                    signal=_signal(case, before, after, original_formatted[i]),
                    before_passed=original[i],
                    after_passed=after.outcome == "pass",
                    before_truncated=before.finished is False,
                    after_truncated=after.finished is False,
                    output_changed=before.output != after.output,
                )
            )
    priority = (
        "reference_lost",
        "new_failure",
        "recovered_format",
        "new_pass",
        "changed_failure",
        "both_truncated",
        "changed_pass",
        "unchanged",
    )
    ordered = sorted(observations, key=lambda r: priority.index(r.signal))
    candidates = list(
        dict.fromkeys(
            r.position
            for r in ordered
            if r.signal in priority[:4]
            and (data.request.cases[r.position - 1].expected or "").strip()
        )
    )
    if positions:
        preview = [r for r in ordered if r.position in positions]
    else:
        # With many seeds, a small number of cases can fill the preview. Reserve
        # one row per trace candidate so every automatic probe remains inspectable.
        selected = set(candidates[:12])
        indices: set[int] = set()
        for i, row in enumerate(ordered):
            if row.position in selected:
                indices.add(i)
                selected.remove(row.position)
            if not selected:
                break
        for i in range(min(len(ordered), 80)):
            if len(indices) >= 80:
                break
            indices.add(i)
        preview = [ordered[i] for i in sorted(indices)]
    if show_answers:
        preview = [_preview(r, data, strength) for r in preview]
    targets = [r for r in observations if r.role == "target"]
    return Behavior(
        target_observations=len(targets),
        regression_observations=len(cases) - len(targets),
        choice_observations=sum(
            c.adapter is not None and c.adapter.kind == "multiple_choice" for c in cases
        ),
        target_gains=sum(r.after_passed and not r.before_passed for r in targets),
        target_losses=sum(r.before_passed and not r.after_passed for r in targets),
        format_recoveries=sum(r.signal == "recovered_format" for r in targets),
        reference_losses=sum(r.signal == "reference_lost" for r in observations),
        persistent_target_truncations=sum(r.signal == "both_truncated" for r in targets),
        changed_failures=sum(
            r.output_changed and not r.before_passed and not r.after_passed for r in observations
        ),
        arms=arms,
        observations=preview,
        preview_omitted=len(observations) - len(preview),
        trace_candidates=candidates[:12],
    )
