"""Compare discovery rules on one saved development dial in a self-contained page.

The Python selector computes every scenario. Native radio buttons reveal one result
at a time. The optional experiment caption is escaped and limited to 260 characters.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Sequence

from nrly.contracts import NrlyError
from nrly.dial_influence import DialInfluence
from nrly.exploration import (
    DialExploration,
    TradeoffPoint,
    explore_dial,
    max_broken_cases,
    reasons_for,
)
from nrly.lever_contracts import Dial, DiscoveryRule, DiscoverySelection, StrengthWindow
from nrly.lever_report import MAX_REPORT_BYTES, _e

_RULES = {
    "recorded": "Recorded rule",
    "zero_losses": "No new losses",
    "higher_gain": "Higher gain",
    "one_more_loss": "One more loss",
    "lower_gain": "Lower gain",
}
_NEXT = {
    "plan_confirmation": "Freeze this edit and plan a fresh held-out test.",
    "test_neighboring_strengths": "Test neighboring strengths to see how far the gain extends.",
    "repeat_seeds": "Repeat with additional seeds to check whether the gain persists.",
    "review_regressions": "Inspect the newly broken cases before testing a smaller edit.",
    "revise_direction": "Revisit the edit direction or the development cases.",
}
_REASONS = {
    "below_target_gain": "Gain too low",
    "too_many_new_failures": "Too many losses",
    "missing_measurement": "Missing measurement",
}


def _strength(value: float | None) -> str:
    return "none" if value is None else str(value).removesuffix(".0")


def _gain(value: float) -> str:
    if value == 0:
        return "0"
    return f"{value * 100:+.2g}" if abs(value) < 0.001 else f"{value * 100:+.1f}"


def _limit(value: float) -> str:
    return f"{value * 100:.5g}"


def _label(index: int, label: str, rule: DiscoveryRule) -> str:
    checked = " checked" if index == 0 else ""
    return (
        f'<input type="radio" name="rule" id="rule-{index}" aria-controls="view-{index}"'
        f'{checked}><label for="rule-{index}"><strong>{label}</strong>'
        f"<span>≥ {_limit(rule.minimum_target_gain)} pp gain"
        f" · ≤ {_limit(rule.maximum_new_failure_rate)}% lost</span></label>"
    )


def _readout(
    dial: Dial,
    data: DialExploration,
    selection: DiscoverySelection,
    window: StrengthWindow | None,
    sensitivity: DialInfluence | None,
) -> str:
    choice = selection.suggested_strength
    passing = ""
    if choice is None:
        headline = "No match"
        reason = (
            "Every strength with enough gain broke too many regression cases."
            if selection.next_step == "review_regressions"
            else "No measured strength reached the minimum gain."
        )
    else:
        headline = f"Strength {_strength(choice)}"
        assert window is not None
        chosen = next(p for p in dial.points if p.strength == choice)
        total = (data.cases - data.regression_cases) * len(data.seeds)
        before = round(dial.baseline_target_rate * total)
        after = round(chosen.target_rate * total)
        unit = "target cases" if len(data.seeds) == 1 else "target executions"
        passing = (
            f'<p class="passing">Passed <b>{after} of {total}</b> {unit} '
            f"against <b>{before} of {total}</b> originally.</p>"
        )
        reason = (
            "Only one strength in this region qualifies."
            if window.points == 1
            else f"{window.points} consecutive tested strengths qualify from "
            f"{_strength(window.low)} to {_strength(window.high)}."
        )
    original = data.recorded_selection.suggested_strength
    match = (
        "Matches the recorded suggestion."
        if choice == original
        else f"Recorded suggestion was {_strength(original)}."
    )
    if data.recorded_nomination != original:
        match += f" Operator override retained at {_strength(data.recorded_nomination)}."
    influence = ""
    if sensitivity is not None:
        item = DialInfluence.model_validate(sensitivity.model_dump(), strict=True)
        if (
            item.dial_digest != data.dial_digest
            or item.cases != data.cases
            or item.suggested_strength != choice
            or item.next_step != selection.next_step
            or max(item.strength_changes, item.next_step_changes) > data.cases
        ):
            raise NrlyError("invalid_dial", "the sensitivity result belongs to another decision")
        influence = (
            '<div class="sensitivity"><strong>Leave one case out</strong>'
            f"<p>Strength changed in <b>{item.strength_changes} of {item.cases}</b> checks. "
            f"The next step changed in <b>{item.next_step_changes} of {item.cases}</b>.</p></div>"
        )
    return (
        '<div class="decision"><p>Provisional suggestion</p>'
        f'<h2>{headline}</h2>{passing}<p>{reason}</p><p class="comparison">{match}</p>'
        f'<div class="next"><strong>Next experiment</strong><p>{_NEXT[selection.next_step]}</p>'
        f"</div>{influence}</div>"
    )


def _chart(data: DialExploration, selection: DiscoverySelection) -> str:
    # Use one axis range for every scenario so switching thresholds never rescales the data.
    gains = [p.target_gain for p in data.points if p.target_gain is not None]
    low = min(0.0, *gains)
    high = max(
        *gains,
        data.selection.rule.minimum_target_gain,
        *(item.selection.rule.minimum_target_gain for item in data.scenarios),
    )

    def y(value: float) -> float:
        return 31 + 134 * (1 - (value - low) / (high - low))

    zero = y(0)
    minimum = y(selection.rule.minimum_target_gain)
    bars: list[str] = []
    for point in data.points:
        gain = point.target_gain
        marker = "in" if point.strength in selection.eligible_strengths else "out"
        if point.strength == selection.suggested_strength:
            marker = "pick"
        if gain is None:
            mark = '<text x="50%" y="100">Missing</text>'
        else:
            pos = y(gain)
            text = pos - 15 if gain >= 0 else pos + 24
            mark = (
                f'<line class="stem" x1="50%" x2="50%" y1="{zero:.3f}" y2="{pos:.3f}"/>'
                f'<circle cx="50%" cy="{pos:.3f}" r="5"/>'
                f'<text x="50%" y="{text:.3f}">{_gain(gain)}</text>'
            )
        bars.append(
            f'<div class="bar {marker}"><svg width="100%" height="198" aria-hidden="true">'
            f'<path class="guide" d="M0 {zero:.3f}h2000"/>'
            f'<path class="floor" d="M0 {minimum:.3f}h2000"/>{mark}</svg>'
            f"<b>{_strength(point.strength)}</b></div>"
        )
    return (
        "<figure><figcaption><strong>Target gain</strong>"
        f"<span>Minimum +{_limit(selection.rule.minimum_target_gain)} pp</span></figcaption>"
        '<div class="scroll" tabindex="0" role="region" aria-label="Target gain by strength">'
        f'<div class="bars" aria-hidden="true">{"".join(bars)}</div></div>'
        '<div class="axis">Edit strength in tested order</div></figure>'
    )


def _row(point: TradeoffPoint, selection: DiscoverySelection, data: DialExploration) -> str:
    head = f'<th scope="row">{_strength(point.strength)}</th>'
    repeated = len(data.seeds) > 1
    if not point.measured:
        span = 5 if repeated else 4
        return f'<tr>{head}<td colspan="{span}" class="missing">Missing measurement</td></tr>'
    assert point.target_gain is not None and point.worst_seed_gain is not None
    assert point.newly_broken_cases is not None and point.new_failure_rate is not None
    if point.strength == selection.suggested_strength:
        marker, result = "pick", "Suggested"
    elif point.strength in selection.eligible_strengths:
        marker, result = "in", "Eligible"
    else:
        marker = "out"
        result = " · ".join(_REASONS[why] for why in reasons_for(point, selection.rule))
    worst = f"{_gain(point.worst_seed_gain)} pp"
    seed_column = f'<td class="wide">{worst}</td>' if repeated else ""
    seed_note = f'<small class="compact">Worst {worst}</small>' if repeated else ""
    frontier = '<small class="compact">Frontier</small>' if point.on_frontier else ""
    return (
        f'<tr class="{marker}">{head}<td>{_gain(point.target_gain)} pp{seed_note}</td>'
        f"{seed_column}<td>{point.newly_broken_cases} / {data.regression_cases}</td>"
        f'<td class="wide">{"Yes" if point.on_frontier else "No"}</td>'
        f"<td>{result}{frontier}</td></tr>"
    )


def _panel(
    index: int,
    dial: Dial,
    data: DialExploration,
    selection: DiscoverySelection,
    window: StrengthWindow | None,
    sensitivity: DialInfluence | None,
) -> str:
    rows = "".join(_row(point, selection, data) for point in data.points)
    seed_heading = '<th class="wide">Worst seed</th>' if len(data.seeds) > 1 else ""
    cap = max_broken_cases(selection.rule, data.regression_cases)
    return (
        f'<section id="view-{index}" aria-labelledby="rule-{index}"><div class="display">'
        f"{_readout(dial, data, selection, window, sensitivity)}{_chart(data, selection)}</div>"
        '<div class="results"><h3>Strength comparison</h3>'
        f"<span>Allowed new losses <b>{cap} of {data.regression_cases}</b> regression cases"
        '</span></div><div class="scroll" tabindex="0" role="region" '
        'aria-label="Measured strengths and rule decisions"><table class="compare">'
        f"<thead><tr><th>Strength</th><th>Target gain</th>{seed_heading}"
        '<th>Newly broken</th><th class="wide">On frontier</th><th>Decision</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></div></section>"
    )


def _intervals(dial: Dial) -> str:
    rows = []
    for point in dial.points:
        cells = "".join(
            f"<td>{_gain(effect.ci_low)} to {_gain(effect.ci_high)} pp "
            f"({_limit(effect.confidence)}%)</td>"
            for effect in (point.inference.target, point.inference.regression)
        )
        rows.append(f'<tr><th scope="row">{_strength(point.strength)}</th>{cells}</tr>')
    return (
        "<details><summary>Inspect uncertainty</summary>"
        "<p>These confidence intervals describe changes in pass rate versus the original. "
        "They stay fixed across discovery rules. Regression intervals measure net change, "
        "which can hide individual losses.</p>"
        '<div class="scroll" tabindex="0" role="region" aria-label="Confidence intervals">'
        "<table><thead><tr><th>Strength</th><th>Target interval</th>"
        f"<th>Regression interval</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
        "</div></details>"
    )


def render_exploration(
    dial: Dial,
    *,
    rule: DiscoveryRule | None = None,
    context: str | None = None,
    influence: Sequence[DialInfluence] = (),
) -> str:
    """Render aggregate-only development scenarios without loading a model or writing files."""
    data = explore_dial(dial, rule)
    current = (
        "Recorded rule" if data.selection.rule == data.recorded_selection.rule else "Your rule"
    )
    views = [(current, data.selection, data.window)]
    views.extend((_RULES[item.name], item.selection, item.window) for item in data.scenarios)
    checks = {item.rule: item for item in influence}
    if len(checks) != len(influence) or len(influence) > 6:
        raise NrlyError("invalid_dial", "provide up to six distinct case sensitivity results")
    controls = "".join(
        _label(index, name, selection.rule)
        + _panel(index, dial, data, selection, window, checks.get(selection.rule))
        for index, (name, selection, window) in enumerate(views)
    )
    seeds = len(data.seeds)
    caption = f'<p class="context">{_e(context, 260)}</p>' if context else ""
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<meta http-equiv="Content-Security-Policy" content="{_CSP}">'
        '<meta name="referrer" content="no-referrer"><title>Dial explorer | nrly</title>'
        f"<style>{_CSS}</style></head><body><main><header>{_LOGO}<h1>Dial explorer</h1>"
        f"<p>{data.cases} development cases · {seeds} seed{'s' if seeds != 1 else ''}</p>"
        f"{caption}</header>"
        "<fieldset><legend>Compare discovery rules</legend>"
        "<p>Switch limits to see which edits qualify on the same measurements.</p>"
        f'<div class="rules">{controls}</div></fieldset>'
        '<p class="note">Gain is the change in target passing rate in percentage points (pp). '
        "A regression case counts as newly broken if it went from passing to failing on any seed."
        f"</p>{_intervals(dial)}<details><summary>How the suggestion works</summary>"
        "<p>The longest run of eligible strengths wins. A gap or a change of sign breaks a run. "
        "Ties favor higher worst-seed gain, then higher mean gain, then a smaller edit.</p>"
        "<p>A strength is on the frontier if no other measurement improves gain or reduces losses "
        "without making the other measure worse. The suggestion also considers neighbors and "
        "seeds, so it may be off the frontier.</p>"
        "<p>Limits apply before rounding. The chart spaces strengths equally and shows only "
        "observed changes. Repeated seeds reuse the same cases.</p></details>"
        "<footer><p>Development evidence only. A fresh held-out test is needed for confirmation."
        f"</p><code>Dial {data.dial_digest[:12]}</code></footer></main></body></html>"
    )
    if len(page.encode("utf-8")) > MAX_REPORT_BYTES:
        raise NrlyError("lever_report_too_large", "the dial explorer exceeds the page size limit")
    return page


# The project wordmark from docs/assets/nrly-hero.svg, inline for offline viewing.
_LOGO = (
    '<svg viewBox="0 0 433 190" role="img" aria-label="nrly" width="68" height="30">'
    '<path d="M0 140V30H28V43Q45 27 68 27Q110 27 110 74V140H80V79Q80 55 59 55'
    "Q30 55 30 82V140Z M132 140V30H160V49Q178 27 207 27H217V57H204Q163 57 163 91"
    "V140Z M242 0H273V111H302V140H242Z M319 30H351L376 102L401 30H433L384 168"
    'Q377 190 350 190H328V162H346Q355 162 358 154L361 145Z"/></svg>'
)

# Hash a single line so Windows newline translation cannot invalidate the policy.
_CSS = "".join(
    """
:root{color-scheme:dark;--ink:#e4eee9;--soft:#a9b9ba;--line:#344448;--paper:#0c1319;
--signal:#c6ff6b;--violet:#c5b4ff;--mono:"Cascadia Mono",Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);
font:1rem/1.5 "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif;
font-variant-numeric:tabular-nums}
main{width:min(74rem,92%);margin:auto;padding:2rem 0;overflow-wrap:anywhere}
h1,h2,h3,p,figure,fieldset,legend{margin:0;padding:0;border:0}
header,footer,.results,figcaption{display:flex;align-items:center;flex-wrap:wrap;gap:1rem}
header{padding-bottom:1.25rem;border-bottom:1px solid var(--line)}
header svg{fill:var(--signal)}
h1{font-size:1.2rem;letter-spacing:-.02em;font-weight:500;padding-left:1rem;
border-left:1px solid var(--line)}
header p{margin-left:auto;color:var(--soft);font:.89rem var(--mono)}
header .context{flex-basis:100%;line-height:1.5;color:var(--ink)}
fieldset,.rules,section,figure,.bar{min-width:0}
fieldset{margin-top:1.7rem}
legend{font-size:clamp(1.55rem,4vw,2rem);font-weight:600;letter-spacing:-.035em}
fieldset>p,.note,details,footer,.comparison{color:var(--soft)}
.rules{display:flex;flex-wrap:wrap;gap:.55rem;margin-top:1.2rem}
input{position:absolute;width:1px;height:1px;clip-path:inset(50%);margin:0}
label{flex:1 1 11rem;padding:.8rem 1rem;border:1px solid var(--line);
cursor:pointer;border-radius:.45rem;line-height:1.4}
label strong{font-size:.98rem;display:flex;align-items:baseline;gap:.55rem}
label strong::before{content:"";flex:none;width:.7rem;height:.7rem;border-radius:100%;
border:1px solid var(--soft)}
label span{display:block;margin-top:.25rem;font-size:.86rem;color:var(--soft)}
label:hover{border-color:var(--soft)}
input:checked+label{border-color:var(--signal);color:var(--signal);background:#1c2a20}
input:checked+label span{color:var(--ink)}
input:checked+label strong::before{background:currentColor;border:1px solid currentColor;
box-shadow:inset 0 0 0 2px #1c2a20}
input:focus-visible+label,summary:focus-visible,.scroll:focus-visible{
outline:3px solid var(--violet);outline-offset:3px}
section{order:1;display:none;flex:1 0 100%;width:100%}
input:checked+label+section{display:block}
.display{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.75fr);
align-items:center;gap:clamp(1rem,4vw,3.5rem);padding:2rem 0}
.decision>p:first-child,figcaption span,.axis,.results span{color:var(--soft);font-size:.9rem}
h2{font-weight:600;font-size:clamp(2rem,4vw,3.3rem);letter-spacing:-.05em;
line-height:1.12;color:var(--signal);margin:.28rem 0 .7rem}
.comparison{font-size:.9rem;margin-top:.3rem}
.passing{margin-bottom:.6rem}
.passing b,.sensitivity b{white-space:nowrap}
.next{border-top:1px solid var(--line);padding-top:.9rem;margin-top:1rem}
.next strong{color:var(--violet);font-size:.9rem}
.next p{margin-top:.2rem}
.sensitivity{margin-top:.85rem;font-size:.9rem;color:var(--soft)}
.sensitivity strong,.sensitivity b{color:var(--ink);font-weight:600}
figure{background:#121e23;border-radius:.6rem;padding:1.25rem 1.4rem 1rem}
figcaption,.results,footer{justify-content:space-between;gap:.42rem 1rem}
figcaption span{color:var(--violet)}
figcaption span::before{content:"";display:inline-block;width:1.7rem;margin-right:.5rem;
border-top:2px dashed currentColor;vertical-align:middle}
.scroll{overflow-x:auto;scrollbar-color:#55716c transparent;scrollbar-width:thin}
.bars{display:flex;margin-top:.75rem}
.bar{flex:1 0 4.15rem;text-align:center;color:var(--soft)}
.bar svg{display:block;overflow:hidden}
.bar b{font:500 .89rem var(--mono)}
.bar text{font:600 13px var(--mono);fill:currentColor;text-anchor:middle;
paint-order:stroke;stroke:#121e23;stroke-width:4px}
.guide{stroke:#657577}
.floor{stroke:var(--violet);stroke-dasharray:5 4}
.stem{stroke:currentColor;stroke-width:3}
.bar circle{fill:#121e23;stroke:currentColor;stroke-width:2}
.bar.in{color:var(--ink)}
.bar.in circle,.bar.pick circle{fill:currentColor}
.bar.pick{background:linear-gradient(#c6ff6b00,#c6ff6b0e);color:var(--signal)}
.pick .stem{stroke-width:5}
.axis{margin-top:.5rem;text-align:center}
.results{padding:1.25rem 0 .8rem;border-top:1px solid var(--line)}
h3{font-size:1.25rem;font-weight:600;letter-spacing:-.02em}
.results b{color:var(--ink)}
table{width:100%;border-collapse:collapse;white-space:nowrap;font:.9rem var(--mono)}
th,td{text-align:right;padding:.75rem 1rem;border-bottom:1px solid #2a393f}
th{font-weight:500}
th:first-child,td:last-child,th:last-child{text-align:left}
thead,td:last-child{font:500 .9rem "Segoe UI",system-ui,sans-serif;color:var(--soft)}
tbody th{position:sticky;left:0;background:var(--paper)}
.pick td,.pick th{background:#1b2c24;color:var(--signal)}
.in td:last-child{color:var(--ink)}
td.missing{font-style:italic}
.compact{display:none}
.note,details,footer{font-size:.9rem}
.note,details{max-width:84ch;margin-top:1rem}
summary{cursor:pointer;color:var(--ink);width:fit-content}
details p{margin-top:.6rem}
footer{border-top:1px solid var(--line);margin-top:1.8rem;padding-top:1rem}
code{font:.85rem var(--mono)}
@media(max-width:52rem){
.display{grid-template-columns:minmax(0,1fr);padding:1.2rem 0}
.next{border:0;padding-top:0;margin-top:.7rem}
figure{padding:1rem .6rem}
header p{flex-basis:100%}
header{row-gap:.6rem}
main{padding:1.15rem 0}
fieldset{margin-top:1.1rem}
label{flex-basis:9rem;padding:.65rem}
label span{font-size:.79rem}
th,td{padding:.7rem}
}
@media(max-width:45rem){
.compare{table-layout:fixed;white-space:normal;font-size:.81rem}
.compare th,.compare td{padding:.65rem .18rem}
.compare thead,.compare td:last-child{font-size:.8rem}
.compare .wide{display:none}
.compare .compact{display:block;font: .75rem "Segoe UI",system-ui,sans-serif;margin-top:.18rem}
.compare th:first-child{width:21%}
.compare th:last-child{width:30%}
.compare td:last-child,.compare th:last-child{padding-left:.6rem}
}
@media(max-width:36rem){
.bar{flex-basis:clamp(2.3rem,11.4vw,4.15rem)}
.bar text{font-size:11px}
}
@media(max-width:24rem){
label{flex-basis:8rem;padding:.55rem .45rem}
label strong{font-size:.84rem;gap:.34rem}
}
@media(forced-colors:active){input:checked+label{outline:2px solid Highlight}
.guide,.floor,.stem,.bar circle{stroke:CanvasText}.bar text{stroke:none;fill:CanvasText}}
""".splitlines()
)
_CSP = (
    "default-src 'none'; style-src 'sha256-"
    + base64.b64encode(hashlib.sha256(_CSS.encode("ascii")).digest()).decode("ascii")
    + "'; base-uri 'none'; form-action 'none'"
)
