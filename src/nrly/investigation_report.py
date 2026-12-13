"""Self-contained, keyboard-accessible investigation report. No scripts or remote assets."""

from __future__ import annotations

import base64
import hashlib

from nrly.behavior import Observation, Score
from nrly.contracts import NrlyError
from nrly.exploration_report import _LOGO
from nrly.investigation import Investigation, summarize_traces
from nrly.investigation_runs import ReferenceOutcome, Trace
from nrly.lever_report import MAX_REPORT_BYTES, _e

_LABEL = {
    "recovered_format": "Format recovered",
    "new_pass": "New pass",
    "new_failure": "New failure",
    "reference_lost": "Expected text lost",
    "both_truncated": "Both hit limit",
    "changed_failure": "Changed failure",
    "changed_pass": "Changed pass",
    "unchanged": "Unchanged",
}
_ARMS = {
    "original": "Original",
    "edited": "Edited",
    "random-direction": "Random direction",
    "wrong-site": "Other site",
}


def _headline(data: Investigation) -> str:
    b = data.behavior
    if b.format_recoveries == b.target_gains and b.target_gains:
        if b.target_gains == 1:
            return "Formatting alone recovers the one new target pass."
        return f"Formatting alone recovers all {b.target_gains} new target passes."
    if b.reference_losses:
        return "Some failing answers lost the expected text."
    if b.format_recoveries:
        return f"Formatting recovers {b.format_recoveries} of {b.target_gains} new target passes."
    if not b.target_gains and not b.target_losses:
        return "The same target answers passed at both settings."
    return f"Strength {data.strength:g} changed which targets passed."


def _bar(count: int, total: int) -> str:
    return (
        f'<div class="meter"><svg width="100%" height="7" aria-hidden="true">'
        f'<rect width="{100 * count / total:.4f}%" height="7" fill="currentColor"/></svg>'
        f"<b>{count}<span> / {total}</span></b></div>"
    )


def _comparison(data: Investigation) -> str:
    b = data.behavior
    chosen = next(row for row in b.arms if row.strength == data.strength)
    rows: list[tuple[str, Score]] = [
        ("Original", b.arms[0].strict),
        (f"Edit × {data.strength:g}", chosen.strict),
    ]
    if b.choice_observations:
        rows.append(("Formatter", b.arms[0].formatted))
    for reference in data.baselines:
        name = (
            "Stricter prompt"
            if reference.method == "prompt"
            else f"{data.work.comparison_max_new_tokens} tokens"
        )
        rows.append((name, reference.strict))
    cells = "".join(
        f'<tr><th scope="row">{name}</th>'
        f"<td>{_bar(score.target_passes, b.target_observations)}</td>"
        f"<td>{_bar(score.regression_passes, b.regression_observations)}</td>"
        f'<td class="loss">{score.broken_regressions}</td></tr>'
        for name, score in rows
    )
    return (
        '<table class="scores"><thead><tr><th>Intervention</th><th>Targets</th>'
        f"<th>Regressions</th><th>Lost</th></tr></thead><tbody>{cells}</tbody></table>"
        '<p class="muted">Counts show passes. Lost counts previously passing regression '
        "answers that failed. All alternatives use the unedited model.</p>"
    )


def _strengths(data: Investigation) -> str:
    rows = "".join(
        f"<tr><th>{'Original' if a.strength is None else f'× {a.strength:g}'}</th>"
        f"<td>{a.strict.target_passes}</td><td>{a.formatted.target_passes}</td>"
        f"<td>{a.formatted_target_disagreements}</td></tr>"
        for a in data.behavior.arms
    )
    return (
        '<details class="method"><summary>Compare formatting across strengths</summary>'
        "<p>For completed multiple-choice answers only, the formatter replaces a full, "
        "uniquely labeled option echoed from the user prompt with its registered label. "
        "It never looks at the answer key. The strict scorer then checks the result.</p>"
        "<table><thead><tr><th>Strength</th><th>Strict</th><th>Formatted</th>"
        f"<th>Different</th></tr></thead><tbody>{rows}</tbody></table>"
        "<p>Different counts target outcomes that differ from the formatted original, "
        "paired by case and seed. Zero means exactly the same set passed.</p></details>"
    )


def _trace(trace: Trace) -> str:
    rows = "".join(
        f"<tr><th>{_ARMS[p.arm]}</th><td>{p.first_token_probability:.2%}</td>"
        f"<td>{p.eos_after_answer:.2%}</td><td>{p.prompt_activation_delta_l2:.3g}</td>"
        f"<td>{p.answer_logprob:.3g}</td></tr>"
        for p in trace.probes
    )
    return (
        '<div class="trace"><h3>What moved at this site?</h3>'
        "<table><thead><tr><th>Probe</th><th>First token</th><th>Stop</th>"
        f"<th>Δ act.</th><th>Log P</th></tr></thead><tbody>{rows}</tbody></table>"
        f'<p class="muted">The answer has {trace.answer_tokens} '
        f"{'token' if trace.answer_tokens == 1 else 'tokens'}. "
        "First token measures its opening token. Stop measures end-of-sequence probability "
        "immediately after the whole answer. Δ act. is the distance from the original "
        f"activation at the last prompt token ({trace.activation_width} values, L2). "
        "Log P covers the whole answer before stopping.</p></div>"
    )


def _alternative(name: str, outcome: ReferenceOutcome) -> str:
    status = "Pass" if outcome.passed else "Hit limit" if outcome.truncated else "Fail"
    output = ""
    if outcome.output is not None:
        clipped = " …" if outcome.clipped else ""
        output = f"<pre>{_e(outcome.output) or '∅'}{clipped}</pre>"
    return f"<div>{name} · {status}{output}</div>"


def _case(
    row: Observation,
    trace: Trace | None,
    seeds: int,
    alternatives: list[ReferenceOutcome],
) -> str:
    flag = row.signal
    group = (
        "loss"
        if flag in ("reference_lost", "new_failure")
        else "gain"
        if flag in ("new_pass", "recovered_format")
        else "limit"
        if flag == "both_truncated"
        else "other"
    )
    tag = f" · seed {row.seed}" if seeds > 1 else ""
    answers = row.answers
    previous = "Pass" if row.before_passed else "Fail"
    current = "Pass" if row.after_passed else "Fail"
    note = ""
    if answers:
        note = f"<p>Expected <code>{_e(answers.expected, 512)}</code>"
        note += " (preview clipped)</p>" if answers.clipped else "</p>"
    detail = "".join(
        f"<p>{side} hit the token limit.</p>"
        for side, cut in (("Original", row.before_truncated), ("Edit", row.after_truncated))
        if cut
    )
    if flag == "reference_lost":
        detail += "<p>The expected text disappeared. Check the meaning manually.</p>"
    if alternatives:
        if (
            row.role == "regression"
            and row.before_passed
            and any(not a.passed for a in alternatives)
        ):
            group += " lost"
        detail += (
            '<div class="pair">'
            + _alternative("Stricter prompt", alternatives[0])
            + _alternative("More tokens", alternatives[1])
            + "</div>"
        )
    if trace:
        detail += _trace(trace)
    else:
        detail += f"<p>No model probe shown for position {row.position}.</p>"
    before = _e(answers.before, 110) if answers else previous
    after = _e(answers.after, 110) if answers else current
    if answers and (len(answers.before) > 110 or len(answers.after) > 110):
        detail = (
            f'<div class="pair"><div>Original · {previous}<pre>{_e(answers.before)}</pre></div>'
            f"<div>Edited · {current}<pre>{_e(answers.after)}</pre></div></div>" + detail
        )
    return (
        f'<details class="row {group}{" probed" if trace else ""}"><summary>'
        f'<span class="id">#{row.position}{tag}</span>'
        f'<span class="flag">{_LABEL[flag]}</span>'
        f"<code>{before or '∅'}</code><code>{after or '∅'}</code>"
        f'<span class="plus" aria-hidden="true"></span></summary>'
        f'<div class="inside"><p>{row.role.capitalize()} · {previous} → {current}</p>'
        f"{note}{detail}</div></details>"
    )


def _summary(data: Investigation) -> str:
    comparison = summarize_traces(data)
    if not comparison:
        return ""
    answer = comparison.mean_answer_probability
    stop = comparison.mean_stop_probability
    n = len(comparison.positions)
    rows = "".join(
        f"<tr><th>{_ARMS[arm]}</th><td>{answer[arm]:.2%}</td><td>{value:.2%}</td></tr>"
        for arm, value in stop.items()
    )
    return (
        '<section class="finding"><div><h2>Did the model know when to stop?</h2>'
        f"<p>Among {n} newly passing targets with a one-token answer, the correct token "
        f"ranked first before and after the edit in {comparison.top_rank_before_and_after} "
        f"of {n}. The chance of stopping after it rose in {comparison.higher_stop_probability} "
        f"of {n}.</p>"
        '<p class="muted">Mean raw probabilities on selected cases. Each position counts once. '
        "These probes cannot establish a general mechanism.</p></div>"
        f"<table><thead><tr><th>Probe</th><th>Answer</th><th>Stop after</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></section>"
    )


def _cases(data: Investigation) -> str:
    observations = data.behavior.observations
    traces = {t.position: t for t in data.traces}
    rows = "".join(
        _case(o, traces.get(o.position), len(data.seeds), [b.outcomes[i] for b in data.baselines])
        for i, o in enumerate(observations)
    )
    losses = sum(
        o.role == "regression"
        and o.before_passed
        and any(not b.outcomes[i].passed for b in data.baselines)
        for i, o in enumerate(observations)
    )
    important = {
        i
        for i, o in enumerate(observations)
        if o.signal in ("new_failure", "reference_lost", "new_pass", "recovered_format")
    }
    traced = {i for i, o in enumerate(observations) if o.position in traces}
    limits = sum(o.signal == "both_truncated" for o in observations)
    filters = [
        ("focus", "Gains & risks", len(important)),
        ("probes", "Probed", len(traced) if traced != important else 0),
        ("losses", "Baseline losses", losses),
        ("limits", "Hit limit twice", limits),
        ("all", "All shown", len(observations)),
    ]
    controls = "".join(
        f'<input type="radio" name="view" id="{key}"{" checked" if key == default else ""}>'
        f'<label for="{key}">{text} <span>{n}</span></label>'
        for default in [next(k for k, _, n in filters if n)]
        for key, text, n in filters
        if n
    )
    omitted = data.behavior.preview_omitted
    return (
        "<section><h2>Inspect the answers</h2>"
        '<p class="muted">Open a row to inspect its score and any model probes. '
        "Positions start at 1 in the original request.</p>"
        f"<fieldset><legend>Filter observations</legend>{controls}"
        '<p class="explain">Open a case to see which alternative lost the original pass.</p>'
        '<div class="rows">'
        '<div class="labels"><span>Case</span><span>Observation</span>'
        f"<span>Original</span><span>Edited</span></div>{rows}</div></fieldset>"
        + (
            f'<p class="muted">{omitted} other observations omitted. Select with --case.</p>'
            if omitted
            else ""
        )
        + "</section>"
    )


def render_investigation(data: Investigation, *, example: bool = False) -> str:
    b = data.behavior
    n = len(data.seeds)
    total = (b.target_observations + b.regression_observations) // n
    title = (
        "Qwen3-0.6B"
        if example
        else ("Engineering fixture" if data.scope == "engineering_fixture" else "Local model")
    )
    answers = any(o.answers is not None for o in b.observations)
    disclosure = (
        "Public example answers"
        if example
        else "Private answer previews included"
        if answers
        else "Answers hidden. Use --show-answers to include them."
    )
    rule = f"{data.recorded_nomination:g}" if data.recorded_nomination is not None else "none"
    suffix = (
        f"<p>Prompt suffix <code>{_e(data.work.prompt_suffix)}</code></p>"
        if data.work.prompt_suffix
        else ""
    )
    params = ", ".join(_e(x, 200) for x in data.parameters)
    next_steps = "".join(f"<li>{_e(step)}</li>" for step in data.next_steps)
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<meta http-equiv="Content-Security-Policy" content="{_CSP}">'
        '<meta name="referrer" content="no-referrer"><title>Behavior investigation | nrly</title>'
        f"<style>{_CSS}</style></head><body><main><header>{_LOGO}<b>Behavior investigation</b>"
        f"<span>{title} · {total} cases · {n} seed{'s' if n != 1 else ''}</span></header>"
        f'<section class="intro"><div><p class="site">Strength {data.strength:g} · {params}</p>'
        f"<h1>{_headline(data)}</h1><p>Targets gained {b.target_gains} passes and lost "
        f"{b.target_losses}. The expected text disappeared from <strong>{b.reference_losses} "
        f"failing answers</strong>. Both runs hit the token limit on "
        f"{b.persistent_target_truncations} targets.</p></div>"
        f"<div>{_comparison(data)}</div></section>"
        f'<p class="notice">{disclosure} · Development only · Recorded nomination {rule}</p>'
        f"{_summary(data)}{_cases(data)}<section><h2>What to test next</h2><ul>{next_steps}</ul>"
        + (_strengths(data) if b.choice_observations else "")
        + '<details class="method"><summary>Evidence and limits</summary>'
        f"<p>{_e(data.interpretation)}</p><p>The original token limit was {data.max_new_tokens}. "
        f"This investigation used {data.work.generation_cases} new generations and "
        f"{data.work.diagnostic_forwards} teacher-forced forwards. Probes use the original "
        "prompt once per case and arm, independent of sampling seeds. The controls use the "
        "same strength in another direction or at another site when available.</p>"
        f"{suffix}<p>Entry <code>{data.entry_id}</code></p><p>Dial <code>{data.dial_digest}"
        "</code></p></details></section></main></body></html>"
    )
    if len(page.encode("utf-8")) > MAX_REPORT_BYTES:
        raise NrlyError("report_too_large", "select fewer cases with --case to fit the page")
    return page


_CSS = "".join(
    """
:root{color-scheme:dark;--ink:#e4f3ee;--paper:#0c151c;--dim:#a7bfbe;--line:#30444d;
--green:#c6ff6b;--warn:#ffae89;--iris:#c5b4ff;--mono:Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}body{background:var(--paper);color:var(--ink);margin:0;
font:1rem/1.5 "Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(92%,1130px);margin:auto;padding:1rem 0 4rem;overflow-wrap:anywhere}
header{display:flex;align-items:center;gap:1.2rem;flex-wrap:wrap;padding:.65rem 0 1.25rem;
border-bottom:1px solid var(--line)}header svg{fill:var(--green)}header b{font-weight:500}
header span{margin-left:auto;color:var(--dim);font-size:.92rem}
.intro{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);align-items:center;
gap:5%;padding:2.1rem 0 1.65rem}.site{font: .88rem/1.4 var(--mono);color:var(--green)}
h1,h2,h3,p,pre{margin:0}h1{font-size:clamp(2rem,3.65vw,3rem);line-height:1.07;
font-weight:600;letter-spacing:-.045em;margin:.64rem 0 1rem;text-wrap:balance}
h2{font-size:1.6rem;letter-spacing:-.025em;font-weight:550}h3{font-size:1rem}
strong,.loss{color:var(--warn)}strong{font-weight:600}
table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:.91rem}
td,th{border-bottom:1px solid var(--line);padding:.65rem .3rem;text-align:right}
th:first-child{text-align:left;padding-left:0;width:30%}th{font-weight:500}
thead{color:var(--dim);font-size:.84rem}.scores th:last-child{width:10%}
.meter{display:flex;align-items:center;gap:.6rem;justify-content:end}
.meter svg{flex:1;min-width:0;background:#293842;color:var(--green)}
td:nth-child(3) svg{color:var(--iris)}.meter b{white-space:nowrap;font:1rem var(--mono)}
.meter span{color:var(--dim);font-size:.83rem}
.muted,.notice,.inside{color:var(--dim);font-size:.91rem}
table+p.muted,.method p,.inside p+p{margin-top:.75rem}
.notice{border-left:3px solid var(--iris);background:#1a2633;padding:.64rem 1rem}
.finding{display:grid;grid-template-columns:1.15fr 1fr;gap:6%;align-items:center}
.finding p{margin-top:.5rem}.finding th:first-child{width:43%}
.finding tbody tr:nth-child(2){color:var(--green)}
@media(max-width:880px){.finding{display:block}.finding table{margin-top:.6rem}}
section{padding-top:1.75rem}fieldset{border:0;padding:0;margin:1rem 0 0;min-width:0}
input,legend{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
label{display:inline-block;color:var(--dim);cursor:pointer;font-size:.92rem;
padding:.45rem .75rem;margin:0 .4rem .4rem 0;border:1px solid var(--line);border-radius:.4rem}
label span{font: .9rem var(--mono);margin-left:.32rem}
input:checked+label{background:var(--green);color:var(--paper);border-color:var(--green)}
input:focus-visible+label,summary:focus-visible{outline:2px solid var(--iris);outline-offset:2px}
#focus:checked~.rows .row:not(.loss,.gain),#probes:checked~.rows .row:not(.probed),
#limits:checked~.rows .row:not(.limit),#losses:checked~.rows .row:not(.lost){display:none}
.explain{display:none;color:var(--warn);font-size:.9rem;margin:.3rem 0}
#losses:checked~.explain{display:block}
.labels,.row summary{display:grid;grid-template-columns:10% 23% 1fr 1fr 1.4rem;
gap:.7rem;align-items:center;padding:.74rem .5rem}.labels{color:var(--dim);font-size:.83rem}
.row{border-top:1px solid var(--line);color:var(--dim)}
.row:last-child{border-bottom:1px solid var(--line)}
summary{cursor:pointer}.row summary{list-style:none}
.row summary::-webkit-details-marker{display:none}
.row[open],.row summary:hover{background:#14232b}.id,code,pre{font:.94rem/1.42 var(--mono)}
.flag{font-size:.91rem}.loss .flag{color:var(--warn)}.gain .flag{color:var(--green)}
.limit .flag{color:var(--iris)}code,pre,.trace{color:var(--ink)}.plus::after{content:"+"}
.plus{font-size:1.25rem;text-align:center}.row[open] .plus::after{content:"−"}
.inside{padding:.1rem 1rem 1.3rem}.pair{display:grid;grid-template-columns:1fr 1fr;
gap:1rem;margin:1rem 0}.pair div{min-width:0}pre{white-space:pre-wrap;
background:var(--paper);padding:.75rem;margin-top:.25rem}.trace{margin-top:1rem}
.trace table{max-width:800px}.trace th:first-child{width:25%}
.trace tbody tr:nth-child(2){color:var(--green)}
.method{margin-top:.75rem;max-width:78ch}.method summary{color:var(--iris)}
ul{padding-left:1.2rem}li{margin:.35rem 0}
@media(max-width:880px){.intro{display:block;padding:1.3rem 0}.scores{margin-top:.8rem}
header{gap:.6rem 1rem}.labels,.row summary{grid-template-columns:9% 25% 1fr 1fr 1rem}}
@media(max-width:590px){header span{margin:0;flex-basis:100%}.meter svg{display:none}
.meter b,.meter span,table,.trace th,.scores th{font-size:.79rem}th,td{padding:.56rem .12rem}
.scores th:first-child{width:32%}.scores th:last-child{width:12%}
.labels{display:none}.row summary{grid-template-columns:1fr 1fr 1rem;gap:.3rem}
.flag{grid-column:2;grid-row:1}.id{grid-column:1;grid-row:1;font-size:.78rem}
.plus{grid-row:1/3;grid-column:3}
.row summary code{grid-row:2}
.row summary code:before{display:block;font: .75rem "Segoe UI",sans-serif;
margin-bottom:.25rem;color:var(--dim);content:"Original"}
.row summary code+code:before{content:"Edited"}
.pair{display:block}.pair div+div{margin-top:.5rem}.inside{padding:.5rem}
label{font-size:.83rem;padding:.4rem .55rem}.trace table{font-size:.72rem}
.trace th:first-child{width:24%}.trace th{font-size:.72rem}code{font-size:.86rem}}
""".splitlines()
)
_HASH = base64.b64encode(hashlib.sha256(_CSS.encode()).digest()).decode()
_CSP = f"default-src 'none'; style-src 'sha256-{_HASH}'; base-uri 'none'; form-action 'none'"
