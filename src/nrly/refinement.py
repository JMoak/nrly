"""Extend a saved development sweep without reauthoring the original inputs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nrly.contracts import NrlyError
from nrly.dial_reuse import original_request, plan_reuse
from nrly.lever_app import DialRequest, dial_lever, lever_map
from nrly.lever_contracts import Dial


def neighboring_strengths(dial: Dial) -> list[float]:
    """Bisect adjacent gaps on the same side of zero, respecting the strength limits."""
    selected = dial.nominated
    if selected is None or dial.discovery is None:
        raise NrlyError(
            "lever_unnominated",
            "No strength is nominated. Choose a new value with --add-strength.",
        )
    sign = math.copysign(1.0, selected)
    center = abs(selected)
    requested = dial.discovery.requested_strengths
    side = sorted(s * sign for s in requested if s * sign > 0)
    index = side.index(center)
    inward = side[index - 1] if index else 0.0
    lower = (inward + center) / 2
    # At an open edge, extend by the same half-step we used toward the baseline.
    upper = (
        (center + side[index + 1]) / 2
        if index + 1 < len(side)
        else min(16.0, center + (center - inward) / 2)
    )
    return sorted(sign * x for x in (lower, upper) if x > 0 and sign * x not in requested)


def refine_dial(
    root: Path,
    entry_id: str,
    *,
    neighbors: bool = False,
    strengths: Sequence[float] = (),
    seeds: Sequence[int] = (),
    retry_missing: bool = False,
    model_cache: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Preview or execute one extension. Only the local receipt can supply prior cases."""
    if not (neighbors or strengths or seeds or retry_missing):
        raise NrlyError(
            "invalid_request",
            "Choose --neighbors, --add-strength, --add-seed or --retry-missing.",
        )
    if retry_missing and (neighbors or strengths or seeds):
        raise NrlyError(
            "invalid_request", "Use --retry-missing alone. Extensions already retry missing runs."
        )
    previous = original_request(root, entry_id)
    dial = lever_map(root).get(entry_id).dial
    assert dial is not None  # original_request requires a dial with a verified baseline
    missing = sorted(set(previous.strengths) - {p.strength for p in dial.points})
    if retry_missing and not missing:
        raise NrlyError("invalid_request", "All requested strengths completed. Nothing to retry.")
    additions = [*strengths, *(neighboring_strengths(dial) if neighbors else [])]
    if neighbors and not additions:
        raise NrlyError("invalid_request", "No distinct neighbor fits. Use --add-strength.")
    # Revalidate limits and duplicates before any model work. Avoid including local case
    # content in errors if an operator supplies an invalid numeric option.
    try:
        request = DialRequest.model_validate(
            {
                **previous.model_dump(),
                "strengths": [*previous.strengths, *additions],
                "seeds": [*previous.seeds, *seeds],
            }
        )
    except ValueError as exc:
        raise NrlyError(
            "invalid_request",
            "Use new, distinct, nonzero strengths between -16 and 16 and distinct unsigned "
            "32-bit seeds. A dial allows up to 32 strengths and 32 seeds.",
        ) from exc
    changes = {
        "previous_entry_id": entry_id,
        "previous_nomination": dial.nominated,
        "added_strengths": sorted(additions),
        "added_seeds": list(seeds),
        "retry_strengths": missing,
    }
    if dry_run:
        return {**changes, **plan_reuse(root, entry_id, request)}
    result = dial_lever(root, entry_id, request, model_cache, reuse=True)
    return {
        **changes,
        "entry_id": result["entry_id"],
        "evidence": result["evidence"],
        "nominated": result["nominated"],
        "window": result["window"],
        "next_step": result["discovery"]["next_step"],
        "advice": result["discovery"]["next_step_reason"],
        "failed": result["failed"],
        "reuse": result["reuse"],
    }
