"""The offline explorer shows the selector's results without exposing raw run content."""

from __future__ import annotations

import base64
import hashlib
import re

import pytest
from test_discovery_usability import measure
from test_lever_report import parse
from test_levers import BASELINE, BREAKS, FLAT, HELPS, HELPS_LESS, _build, _report

from nrly.contracts import NrlyError, canonical_json
from nrly.exploration_report import render_exploration
from nrly.lever_contracts import DiscoveryRule


def test_distinct_rules_reveal_their_own_decisions_and_do_not_change_the_record() -> None:
    loses_one = _report([1] * 8, [0] + [1] * 7)
    dial = measure({0.5: [HELPS_LESS], 1: [loses_one], 2: [FLAT]})
    before = canonical_json(dial)
    page = render_exploration(dial)
    parsed = parse(page)
    assert canonical_json(dial) == before
    inputs = parsed.tags("input")
    assert len(inputs) >= 3 and all(item["type"] == "radio" for item in inputs)
    assert [i for i, item in enumerate(inputs) if "checked" in item] == [0]
    assert [item["id"] for item in inputs] == [label["for"] for label in parsed.tags("label")]
    assert [item["aria-controls"] for item in inputs] == [
        region["id"] for region in parsed.tags("section")
    ]
    views = re.findall("<section .*?</section>", page)
    assert "<h2>Strength 0.5</h2>" in views[0]
    assert "Too many losses" in views[0] and "Gain too low" in views[0]
    assert "Test neighboring strengths" in views[0]
    relaxed = next(view for view in views if "<h2>Strength 1</h2>" in view)
    assert "Recorded suggestion was 0.5" in relaxed
    assert "1 of 8" in relaxed and "fresh held-out test" in relaxed
    assert "Worst seed" not in parsed.text and "97.5%" in parsed.text


def test_custom_rule_override_and_unmeasured_strength_remain_distinct() -> None:
    dial = measure({1: [HELPS_LESS], 3: [BREAKS]}, requested=[1, 2, 3])
    overridden = dial.model_copy(update={"nominated": 3})
    page = render_exploration(overridden, rule=DiscoveryRule(minimum_target_gain=1))
    first = page.split("</section>")[0]
    assert "Your rule" in first and "No match" in first
    assert "Recorded suggestion was 1" in first and "Operator override retained at 3" in first
    assert "Missing measurement" in first and "Inspect the newly broken cases" in first
    assert "Recorded rule" in page and "<h2>Strength 1</h2>" in page
    assert "Development evidence only" in page


def test_seed_variability_is_visible_on_the_measured_row() -> None:
    dial = measure({1: [HELPS, FLAT]}, baseline=[BASELINE, BASELINE], sampled=True)
    parsed = parse(render_exploration(dial))
    assert "Worst seed" in parsed.rows[0]
    assert parsed.rows[1][2] == "0 pp"
    assert "Repeat with additional seeds" in parsed.text


def test_only_escaped_caption_and_fixed_aggregate_copy_reach_the_offline_page() -> None:
    dial = measure({1: [HELPS]})
    hostile = "</section><script>alert(1)</script>\u202e" + "z" * 300 + "caption-tail"
    untrusted = dial.model_copy(
        update={
            "discovery": dial.discovery.model_copy(
                update={"reason": "secret prompt", "next_step_reason": "private answer"}
            )
        }
    )
    page = render_exploration(untrusted, context=hostile)
    parsed = parse(page)
    assert "&lt;script&gt;" in page and "caption-tail" not in page and "\u202e" not in page
    assert "secret prompt" not in page and "private answer" not in page
    for tag in ("script", "img", "iframe", "link", "embed", "object", "form"):
        assert not parsed.tags(tag)
    assert not re.search(r"\s(?:on[a-z]+|src|href|style)\s*=", page, flags=re.I)
    (css,) = re.findall("<style>(.*?)</style>", page, flags=re.S)
    assert "url(" not in css and "@import" not in css
    fingerprint = base64.b64encode(hashlib.sha256(css.encode()).digest()).decode()
    (policy,) = [
        meta["content"]
        for meta in parsed.tags("meta")
        if meta.get("http-equiv") == "Content-Security-Policy"
    ]
    assert policy == (
        f"default-src 'none'; style-src 'sha256-{fingerprint}'; base-uri 'none'; form-action 'none'"
    )


def test_missing_discovery_data_cannot_be_rendered_as_a_recommendation() -> None:
    with pytest.raises(NrlyError) as error:
        render_exploration(_build({1: HELPS}))
    assert error.value.code == "discovery_unavailable"
