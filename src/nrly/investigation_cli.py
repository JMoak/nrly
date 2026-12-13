"""One entry point for offline inspection, model comparisons, and controlled probes."""

from __future__ import annotations

import argparse
from importlib.resources import files
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from nrly.artifacts import read_local_file
from nrly.contracts import NrlyError
from nrly.investigation import Investigation, InvestigationRequest, investigate, summarize_traces
from nrly.investigation_runs import WorkPlan
from nrly.lever_cli import _write_page


def register_investigation(commands: Any) -> None:
    parser = commands.add_parser(
        "investigate", help="debug a development edit and test simpler alternatives"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "source", nargs="?", help="local dial entry ID or investigation-request JSON"
    )
    source.add_argument("--example", action="store_true", help="open the recorded Qwen comparison")
    parser.add_argument("--strength", type=float, help="measured strength (defaults to nomination)")
    parser.add_argument(
        "--case", type=int, action="append", help="1-based position, repeat up to 12"
    )
    parser.add_argument(
        "--show-answers",
        action="store_true",
        help="include private output and reference previews in JSON and HTML",
    )
    parser.add_argument(
        "--baselines",
        action="store_true",
        help="run a stricter prompt and longer decoding on the original",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="probe answer, stop and activation changes with matched controls",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="verify and estimate without execution"
    )
    parser.add_argument("--page", type=Path, help="write a new self-contained HTML report")
    parser.add_argument("--full", action="store_true", help="emit the investigation JSON contract")


def _selection(args: argparse.Namespace) -> InvestigationRequest:
    if args.source.lower().endswith(".json"):
        if args.strength is not None or args.case:
            raise NrlyError("invalid_request", "set strength and positions in the request file")
        path = Path(args.source)
        return InvestigationRequest.model_validate_json(
            read_local_file(path.parent, path.name, 8192)
        )
    return InvestigationRequest(
        entry_id=args.source, strength=args.strength, positions=args.case or []
    )


def _summary(result: Investigation, *, details: bool, probes: bool) -> dict[str, object]:
    data = result.behavior
    original = data.arms[0]
    chosen = next(a for a in data.arms if a.strength == result.strength)
    scores = {
        "original": original.strict.model_dump(),
        "edited": chosen.strict.model_dump(),
    }
    if data.choice_observations:
        scores["original_with_formatter"] = original.formatted.model_dump()
        scores["edited_with_formatter"] = chosen.formatted.model_dump()
    scores.update({b.method: b.strict.model_dump() for b in result.baselines})
    summary: dict[str, object] = {
        "evidence": result.evidence,
        "scope": result.scope,
        "strength": result.strength,
        "recorded_nomination": result.recorded_nomination,
        "observations": {
            "target": data.target_observations,
            "regression": data.regression_observations,
        },
        "target_gains": data.target_gains,
        "target_losses": data.target_losses,
        "gains_recovered_by_formatting": data.format_recoveries,
        "changed_failures": data.changed_failures,
        "expected_text_disappeared": data.reference_losses,
        "persistent_target_truncations": data.persistent_target_truncations,
        "scores": scores,
        "next_steps": result.next_steps,
        "interpretation": result.interpretation,
    }
    if details:
        summary["cases"] = [
            {**o.model_dump(), **{b.method: b.outcomes[i].model_dump() for b in result.baselines}}
            for i, o in enumerate(data.observations)
        ]
        summary["preview_omitted"] = data.preview_omitted
    if result.traces:
        comparison = summarize_traces(result)
        if comparison:
            summary["single_token_target_gains"] = comparison.model_dump()
        if probes:
            summary["traces"] = [t.model_dump() for t in result.traces]
        else:
            summary["traced_positions"] = [t.position for t in result.traces]
    return summary


def execute_investigation(args: argparse.Namespace) -> Investigation | WorkPlan | dict[str, object]:
    if args.dry_run and (args.page or args.show_answers or args.full):
        raise NrlyError("invalid_request", "dry runs only return the work plan")
    if args.page and (args.page.exists() or args.page.is_symlink()):
        raise NrlyError("destination_exists", "choose a new file before running an investigation")
    if args.example:
        if args.strength is not None or args.case or args.baselines or args.trace or args.dry_run:
            raise NrlyError("invalid_request", "the recorded example is fixed and offline")
        raw = files("nrly").joinpath("examples/qwen-investigation.json").read_bytes()
        result = Investigation.model_validate_json(raw)
    else:
        try:
            request = _selection(args)
        except ValidationError as exc:
            raise NrlyError(
                "invalid_request",
                "Choose a local entry, a nonzero strength and up to 12 distinct positions "
                "starting at 1. For files see nrly schema investigation-request.",
            ) from exc
        outcome = investigate(
            args.root,
            request,
            baselines=args.baselines,
            trace=args.trace,
            dry_run=args.dry_run,
            show_answers=args.show_answers,
            model_cache=args.model_cache,
        )
        if isinstance(outcome, WorkPlan):
            return outcome
        result = outcome
    page = {}
    if args.page:
        from nrly.investigation_report import render_investigation

        page = _write_page(args.page, render_investigation(result, example=args.example))
    if args.full:
        return result
    return {
        **page,
        **_summary(
            result,
            details=bool(args.show_answers or args.case) and not page,
            probes=not args.example and not page,
        ),
    }
