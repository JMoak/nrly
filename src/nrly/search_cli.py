"""CLI presentation of a development search. Keep the full evidence available."""

from __future__ import annotations

import argparse
from importlib.resources import files
from typing import Any

from pydantic import ValidationError

from nrly.artifacts import MAX_MANIFEST_BYTES, read_local_file
from nrly.contracts import NrlyError
from nrly.search import SearchRequest, SearchResult, Strategy, lookup, plan_search


def summary(result: SearchResult) -> dict[str, Any]:
    choice = result.selection
    assert choice.edit.parameter is not None
    edit = lookup(result.validation, choice.edit)
    alternative = lookup(result.validation, choice.alternative)
    original = lookup(result.validation, Strategy(method="original"))
    prompt = lookup(result.validation, Strategy(method="prompt"))
    raw_edit = lookup(result.validation, choice.edit.model_copy(update={"formatted": False}))
    formatted = {}
    if result.plan.allow_formatter:
        for row in (original, prompt, raw_edit):
            option = row.strategy.model_copy(update={"formatted": True})
            formatted[f"{option.method}_with_formatter_passes"] = lookup(
                result.validation, option
            ).target_passes
    control = lookup(
        result.validation, choice.edit.model_copy(update={"method": "random-direction"})
    )
    activation = lookup(
        result.validation, choice.edit.model_copy(update={"parameter": choice.activation_site})
    )
    return {
        "evidence": result.evidence,
        "advice": result.advice,
        "reasons": result.reasons,
        "candidate": choice.edit.model_dump(),
        "alternative": choice.alternative.model_dump(),
        "prompt_scope": result.plan.prompt_scope,
        "activation_site": choice.activation_site,
        "seeds": result.plan.seeds,
        "minimum_target_gain": result.plan.rule.minimum_target_gain,
        "maximum_new_failure_rate": result.plan.rule.maximum_new_failure_rate,
        "discovery_net_gain": choice.paired.net_gain,
        "validation": {
            "targets": edit.target_observations,
            "original_passes": original.target_passes,
            "prompt_passes": prompt.target_passes,
            "prompt_regressions_lost": prompt.newly_broken_cases,
            "raw_edit_passes": raw_edit.target_passes,
            **formatted,
            "edit_passes": edit.target_passes,
            "random_control_passes": control.target_passes,
            "activation_site_passes": activation.target_passes,
            "alternative_passes": alternative.target_passes,
            "regression_cases": edit.regression_cases,
            "regression_observations": edit.regression_observations,
            "original_regression_passes": original.regression_passes,
            "edit_regressions_lost": edit.newly_broken_cases,
            "alternative_regressions_lost": alternative.newly_broken_cases,
            **result.paired.model_dump(),
        },
        "candidate_entry": choice.dial_entries[choice.edit.parameter],
        "generation_runs": len(choice.discovery_runs) + len(result.validation_runs),
        "generated_tokens": sum(
            r.generated_tokens
            for r in [*choice.discovery, *result.validation]
            if not r.strategy.formatted
        ),
        "selection_digest": result.selection_digest,
    }


def execute_search(args: argparse.Namespace) -> Any:
    if args.case is not None and not args.example and args.verify is None:
        raise NrlyError("invalid_request", "Use --case only with --verify or --example.")
    if args.example:
        if args.dry_run or args.verify is not None:
            raise NrlyError(
                "invalid_request", "The example is already recorded and always offline."
            )
        result = SearchResult.model_validate_json(
            files("nrly").joinpath("examples/qwen-search.json").read_bytes()
        )
        if args.case is not None:
            from pydantic import TypeAdapter

            from nrly.search_app import CaseInspection

            items = TypeAdapter(list[CaseInspection]).validate_json(
                files("nrly").joinpath("examples/qwen-search-cases.json").read_bytes()
            )
            for item in items:
                if item.position == args.case and item.selection_digest == result.selection_digest:
                    return item
            raise NrlyError("invalid_request", "Use a one-based position in the validation list.")
    else:
        try:
            request = SearchRequest.model_validate_json(
                read_local_file(args.request.parent, args.request.name, MAX_MANIFEST_BYTES)
            )
        except ValidationError as exc:
            problem = exc.errors(include_input=False, include_context=False)[0]
            raise NrlyError("invalid_search", f"Invalid search request. {problem['msg']}") from exc
        if args.dry_run:
            return plan_search(request)
        from nrly.search_app import inspect_validation, search_levers, verify_search

        if args.case is not None:
            return inspect_validation(args.root, request, args.verify, args.case)
        result = (
            verify_search(args.root, request, args.verify)
            if args.verify is not None
            else search_levers(args.root, request, args.model_cache)
        )
    if args.full:
        return result
    source = (
        "recorded_example" if args.example else "verified" if args.verify is not None else "live"
    )
    return {"source": source, **summary(result)}
