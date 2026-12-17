"""CLI adapters for the lever map; every action calls a validated application operation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nrly.artifacts import MAX_MANIFEST_BYTES, read_local_file
from nrly.contracts import CaseSpec, NrlyError, canonical_json
from nrly.lever_contracts import Dial, DiscoveryRule


def _limits(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--min-gain-pp", type=float, help="minimum observed target gain in percentage points"
    )
    command.add_argument(
        "--max-broken-pct", type=float, help="maximum percent of newly broken regression cases"
    )


def _rule(args: argparse.Namespace, dial: Dial | None) -> DiscoveryRule:
    if dial is None:
        raise NrlyError("dial_missing", "Run a development dial before exploring this entry.")
    if dial.discovery is None:
        raise NrlyError(
            "discovery_unavailable",
            "This historical dial lacks loss counts. Run a new dial to explore its limits.",
        )
    settings = dial.discovery.rule.model_dump()
    if args.min_gain_pp is not None:
        settings["minimum_target_gain"] = args.min_gain_pp / 100
    if args.max_broken_pct is not None:
        settings["maximum_new_failure_rate"] = args.max_broken_pct / 100
    return DiscoveryRule.model_validate(settings)


def register_lever_commands(commands: Any) -> None:
    lever = commands.add_parser(
        "lever", help="derive, measure, referee and map tested sites in a model's weights"
    )
    actions = lever.add_subparsers(dest="lever_command", required=True)
    derive = actions.add_parser("derive", help="run a recipe and pencil the result on the map")
    derive.add_argument("request", type=Path)
    search = actions.add_parser(
        "search", help="test candidate sites against simpler options on two development splits"
    )
    source = search.add_mutually_exclusive_group(required=True)
    source.add_argument("request", nargs="?", type=Path, help="lever-search-request JSON")
    source.add_argument("--example", action="store_true", help="inspect the recorded Qwen search")
    mode = search.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="price the search without a model")
    mode.add_argument(
        "--verify", metavar="SELECTION_DIGEST", help="re-score the original local runs offline"
    )
    view = search.add_mutually_exclusive_group()
    view.add_argument("--full", action="store_true", help="return the complete search evidence")
    view.add_argument(
        "--case", type=int, metavar="POSITION",
        help="show one validation prompt and raw outputs with --verify or --example"
    )
    dial = actions.add_parser("dial", help="measure strengths on development cases")
    dial.add_argument("entry")
    dial.add_argument("request", type=Path)
    dial.add_argument(
        "--dry-run", action="store_true", help="estimate work without loading a model"
    )
    dial.add_argument(
        "--reuse", action="store_true",
        help="verify and reuse matching development runs from this entry",
    )
    explore = actions.add_parser(
        "explore", help="try new selection limits on saved measurements, without running a model"
    )
    source = explore.add_mutually_exclusive_group(required=True)
    source.add_argument("entry", nargs="?", help="a local lever entry with a measured dial")
    source.add_argument("--dial", type=Path, help="a standalone nrly-dial/1 JSON file")
    source.add_argument("--example", action="store_true", help="use the included Qwen3-0.6B dial")
    _limits(explore)
    output = explore.add_mutually_exclusive_group()
    output.add_argument("--page", type=Path, help="write a new self-contained HTML workbench")
    output.add_argument(
        "--save-dial", type=Path, help="export the recorded aggregate dial for offline exploration"
    )
    explore.add_argument("--full", action="store_true", help="emit the full dial-exploration JSON")
    explore.add_argument(
        "--with-influence", action="store_true",
        help="include one-case sensitivity checks on a local entry's HTML page",
    )
    influence = actions.add_parser(
        "influence", help="check whether omitting any one development case changes the suggestion"
    )
    influence.add_argument("entry")
    _limits(influence)
    refine = actions.add_parser(
        "refine", help="extend a local dial with nearby strengths or seeds, reusing verified runs"
    )
    refine.add_argument("entry")
    refine.add_argument(
        "--retry-missing", action="store_true",
        help="retry incomplete strengths without expanding the sweep",
    )
    refine.add_argument(
        "--neighbors", action="store_true", help="measure either side of the nominated strength"
    )
    refine.add_argument("--add-strength", type=float, action="append", help="repeatable")
    refine.add_argument("--add-seed", type=int, action="append", help="repeatable")
    refine.add_argument("--dry-run", action="store_true", help="show new and reused work only")
    nominate = actions.add_parser(
        "nominate", help="operator override: choose a tested strength the dial did not"
    )
    nominate.add_argument("entry")
    nominate.add_argument("strength", type=float)
    referee = actions.add_parser(
        "referee", help="operator-only: record held-out evidence and assess the lever"
    )
    referee.add_argument("entry")
    referee.add_argument("request", type=Path)
    referee.add_argument("holdout", type=Path)
    referee.add_argument(
        "--dry-run", action="store_true", help="estimate work without sealing a holdout"
    )
    referee.add_argument(
        "--replication", action="store_true", help="repeat an existing verdict on this runtime"
    )
    legend = actions.add_parser("legend", help="name the direction from an inherited dictionary")
    legend.add_argument("entry")
    legend.add_argument("request", type=Path)
    legend.add_argument("--cache", type=Path, help="decoder cache directory")
    legend.add_argument("--local-file", type=Path, help="read a local dictionary file")
    for name in ("show", "history"):
        actions.add_parser(name).add_argument("entry")
    assessment = actions.add_parser(
        "assess", help="derive current standing without rewriting evidence"
    )
    assessment.add_argument("entry")
    assessment.add_argument("--export", type=Path, help="write a separate immutable assessment")
    listing = actions.add_parser("list", help="latest revision of every lever")
    listing.add_argument("--weights", help="only levers for this base weights digest")
    listing.add_argument("--behavior")
    listing.add_argument(
        "--status", choices=["pencil", "inked", "struck"], help="filter historical marks"
    )
    listing.add_argument(
        "--standing",
        choices=[
            "unassessed",
            "inconclusive",
            "supported",
            "contested",
            "contradicted",
            "harmful",
        ],
    )
    chart = actions.add_parser("map", help="write the offline map page")
    chart.add_argument("destination", type=Path)
    chart.add_argument("--weights", help="only levers for this base weights digest")
    chart.add_argument("--layers", type=int, help="model depth, to show unsurveyed layers")
    chart.add_argument("--title", default="nrly lever map")
    page = actions.add_parser("page", help="write one lever's offline datasheet")
    page.add_argument("entry")
    page.add_argument("destination", type=Path)
    export = actions.add_parser("export", help="write a portable lever bundle")
    export.add_argument("entry")
    export.add_argument("destination", type=Path)
    actions.add_parser("import", help="verify and add a lever bundle").add_argument(
        "bundle", type=Path
    )


def _request(path: Path) -> bytes:
    return read_local_file(path.parent, path.name, MAX_MANIFEST_BYTES)


def _write_page(destination: Path, content: str) -> dict[str, object]:
    if destination.exists():
        raise NrlyError("destination_exists", "choose a new file; pages are never overwritten")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    return {"page": str(destination), "characters": len(content)}


def _summary(entry: Any) -> dict[str, object]:
    from nrly.lever_assessment import assess_lever

    assessment = assess_lever(entry)
    return {
        "id": entry.id,
        "name": entry.name,
        "status": entry.status,
        "standing": assessment.standing,
        "assessment_id": assessment.id,
        "usage": assessment.usage.model_dump(mode="json"),
        "behavior": entry.behavior,
        "weights_sha256": entry.base.weights_sha256,
        "model_id": entry.base.model_id,
        "strength": entry.strength,
        "selectivity": next(
            (point.selectivity for point in entry.dial.points if point.strength == entry.strength),
            None,
        )
        if entry.dial is not None
        else None,
        "verdict": entry.verdict.assessment.verdict if entry.verdict else None,
        "replications": len(entry.replications),
        "contraindications": len(entry.contraindications),
        "parent_id": entry.parent_id,
    }


def execute_lever_command(args: argparse.Namespace) -> tuple[Any, int]:
    from nrly.lever_app import (
        DeriveRequest,
        DialRequest,
        LegendRequest,
        RefereeRequest,
        derive_lever,
        dial_lever,
        legend_lever,
        lever_map,
        nominate_lever,
        referee_lever,
    )

    action = args.lever_command
    if action == "search":
        from nrly.search_cli import execute_search

        return execute_search(args), 0
    if action == "explore":
        return _explore(args), 0
    if action == "influence":
        from nrly.dial_influence import analyze_influence

        rule = _rule(args, lever_map(args.root).get(args.entry).dial)
        return analyze_influence(args.root, args.entry, rule), 0
    if action == "refine":
        from nrly.refinement import refine_dial

        return refine_dial(
            args.root, args.entry, neighbors=args.neighbors,
            strengths=args.add_strength or [], seeds=args.add_seed or [],
            retry_missing=args.retry_missing,
            model_cache=args.model_cache, dry_run=args.dry_run,
        ), 0
    if action == "nominate":
        return nominate_lever(args.root, args.entry, args.strength), 0
    if action == "derive":
        request = DeriveRequest.model_validate_json(_request(args.request))
        return derive_lever(args.root, request, args.model_cache), 0
    if action == "dial":
        dial_request = DialRequest.model_validate_json(_request(args.request))
        if args.dry_run:
            if args.reuse:
                from nrly.dial_reuse import plan_reuse

                return plan_reuse(args.root, args.entry, dial_request), 0
            from nrly.lever_planning import plan_dial

            return plan_dial(args.root, args.entry, dial_request), 0
        value = dial_lever(
            args.root,
            args.entry,
            dial_request,
            args.model_cache,
            reuse=args.reuse,
        )
        return value, 0
    if action == "referee":
        raw = json.loads(_request(args.holdout))
        if not isinstance(raw, list):
            raise NrlyError("invalid_holdout", "holdout file must contain an array of cases")
        referee_request = RefereeRequest.model_validate_json(_request(args.request))
        holdout = [CaseSpec.model_validate(case) for case in raw]
        if args.dry_run:
            from nrly.lever_planning import plan_referee

            return plan_referee(
                args.root,
                args.entry,
                referee_request,
                holdout,
                replication=args.replication,
            ), 0
        value = referee_lever(
            args.root,
            args.entry,
            referee_request,
            holdout,
            args.model_cache,
            replication=args.replication,
        )
        return value, 0 if value["refereed"] and value["final_error_code"] is None else 1
    if action == "legend":
        value = legend_lever(
            args.root,
            args.entry,
            LegendRequest.model_validate_json(_request(args.request)),
            cache=args.cache,
            local_file=args.local_file,
        )
        return value, 0
    levers = lever_map(args.root)
    if action == "assess":
        from nrly.lever_assessment import assess_lever, export_assessment

        entry = levers.get(args.entry)
        return (export_assessment(args.export, entry) if args.export else assess_lever(entry)), 0
    if action == "show":
        return levers.get(args.entry), 0
    if action == "history":
        return [_summary(entry) for entry in levers.history(args.entry)], 0
    if action == "list":
        entries = levers.heads(args.weights)
        if args.behavior:
            entries = [entry for entry in entries if entry.behavior == args.behavior]
        if args.status:
            entries = [entry for entry in entries if entry.status == args.status]
        if args.standing:
            from nrly.lever_assessment import assess_lever

            entries = [entry for entry in entries if assess_lever(entry).standing == args.standing]
        return [_summary(entry) for entry in entries], 0
    if action in {"map", "page"}:
        from nrly.lever_report import render_lever, render_map

        if action == "page":
            return _write_page(args.destination, render_lever(levers.get(args.entry))), 0
        content = render_map(levers.heads(args.weights), title=args.title, layers=args.layers)
        return _write_page(args.destination, content), 0
    if action == "export":
        return {"bundle": str(levers.export(args.entry, args.destination))}, 0
    return _summary(levers.import_bundle(args.bundle)), 0


def _explore(args: argparse.Namespace) -> object:
    from importlib.resources import files

    from nrly.exploration import explore_dial
    from nrly.lever_app import lever_map

    if args.with_influence and (args.entry is None or args.page is None):
        raise NrlyError("invalid_request", "Use --with-influence with a local entry and --page.")
    context = None
    if args.example:
        sample = files("nrly").joinpath("examples", "qwen-dial.json")
        dial = Dial.model_validate_json(sample.read_bytes())
        context = (
            "Qwen3-0.6B · Layer 5 MLP · Can a rank-one edit improve single-letter answers "
            "while preserving capital city answers?"
        )
    elif args.dial is not None:
        dial = Dial.model_validate_json(_request(args.dial))
    else:
        entry = lever_map(args.root).get(args.entry)
        if entry.dial is None:
            raise NrlyError("dial_missing", "Run a development dial before exploring this entry.")
        dial = entry.dial
        context = f"{entry.base.model_id} · {entry.name}"
    rule = _rule(args, dial)
    view = explore_dial(dial, rule)
    if args.page is not None:
        from nrly.dial_influence import DialInfluence, analyze_rules
        from nrly.exploration_report import render_exploration

        checks: list[DialInfluence] = []
        if args.example:
            saved = files("nrly").joinpath("examples", "qwen-influence.json")
            checks = [DialInfluence.model_validate(row) for row in json.loads(saved.read_bytes())]
        elif args.with_influence:
            rules = [rule, *(item.selection.rule for item in view.scenarios)]
            checks = analyze_rules(args.root, args.entry, rules)
        _write_page(
            args.page, render_exploration(dial, rule=rule, context=context, influence=checks)
        )
    if args.save_dial is not None:
        # Regenerate the recorded decision text so arbitrary notes from imported JSON
        # cannot travel as part of a shareable aggregate. Keep any operator nomination.
        aggregate = dial.model_copy(update={"discovery": view.recorded_selection})
        destination: Path = args.save_dial
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(canonical_json(aggregate) + "\n")
    if args.full:
        return view
    choice = view.selection
    selected = next((p for p in view.points if p.strength == choice.suggested_strength), None)
    return {
        "evidence": view.evidence,
        "source": "Qwen/Qwen3-0.6B example" if args.example else args.entry or str(args.dial),
        "recorded_nomination": view.recorded_nomination,
        "suggested_strength": choice.suggested_strength,
        "observed_target_gain_pp": (
            round(100 * selected.target_gain, 6)
            if selected is not None and selected.target_gain is not None else None
        ),
        "newly_broken_cases": selected.newly_broken_cases if selected else None,
        "regression_cases": view.regression_cases,
        "next_step": choice.next_step,
        "advice": choice.next_step_reason,
        "eligible_strengths": choice.eligible_strengths,
        "frontier_strengths": view.frontier_strengths,
        "rule": choice.rule.model_dump(mode="json"),
        "cases": view.cases,
        "seeds": len(view.seeds),
        "page": str(args.page) if args.page else None,
        "saved_dial": str(args.save_dial) if args.save_dial else None,
    }
