# Levers: tested sites and versioned evidence

A **lever** is a place in one exact checkpoint's weights, a direction found by a re-runnable
recipe, and what happened when that direction was edited. nrly records levers on a local
**map** and decides their standing with a registered held-out study.

Three rules shape everything here:

- **Levers, not meanings.** An entry is named by its test and its tensor, for example
  `reply-only.letter@model.layers.27.mlp.down_proj.weight`. Human-readable names appear
  only as attributed hypotheses.
- **Evidence and interpretation.** Recorded `pencil`, `inked` and `struck` marks remain
  historical facts. A separate, versioned assessment considers every recorded study and
  reports `unassessed`, `inconclusive`, `supported`, `contested`, `contradicted` or `harmful`.
  Inconclusive evidence is not refutation. A different runtime is not independence.
- **Recipes, not coordinates.** Coordinates expire with a checkpoint. The entry keeps the
  recipe that produced its direction, so the map can be regenerated on the next one.

Entries pin **weights**, not a machine. Evidence inside an entry records the runtime that
produced it.

## Workflow

| Step | Command | What it does | Evidence it produces |
| --- | --- | --- | --- |
| Derive | `nrly lever derive REQUEST` | Runs a recipe in this process on the loaded model and pencils the result | A direction artifact, a score for every candidate site, and matched controls |
| Search | `nrly lever search REQUEST` | Measures generated answers for every site, then checks one edit against simpler options on fresh cases | [Paired development results](search.md) and a local dial per site |
| Dial | `nrly lever dial ENTRY REQUEST` | Runs the edit at each strength on development cases through the ordinary isolated runner | Exploratory dose-response; nominates one strength or none |
| Explore | `nrly lever explore ENTRY --page review.html` | Switches discovery thresholds on the same measurements | A read-only comparison of suggestions |
| Influence | `nrly lever influence ENTRY` | Recomputes the suggestion while omitting one development case at a time | Local sensitivity to individual cases |
| Investigate | `nrly investigate ENTRY --page behavior.html` | Compares paired outputs and a formatter, with optional fresh baselines and model probes | [Behavior investigation](investigation.md) |
| Refine | `nrly lever refine ENTRY --neighbors` | Checks the original runs and measures the missing strengths | A new development revision linked to its parent |
| Nominate | `nrly lever nominate ENTRY STRENGTH` | Operator override when the dial finds no working window | None; the recorded dial keeps its window, so the override is visible |
| Referee | `nrly lever referee ENTRY REQUEST HOLDOUT` | Operator-only. A registered study on a sealed holdout for exactly the nominated edit | An immutable verdict plus current standing and research usage advice |
| Legend | `nrly lever legend ENTRY REQUEST` | Names the direction from an inherited dictionary | Pencil-only hypotheses with attribution |
| Map | `nrly lever map FILE.html` | Writes the offline map page | No new evidence; aggregates only |

Other commands include `show`, `history`, `list`, `page`, `export`, `import`, and
`referee --replication` to repeat an existing verdict on another runtime. Every revision
is a new content-addressed entry that names its parent; nothing is rewritten.

Request schemas are available from `nrly schema lever-derive-request`,
`lever-dial-request`, `lever-referee-request`, `lever-legend-request`, `recipe`, and `lever`.
Standalone measurements and diagnostics use `dial`, `dial-exploration`, and `dial-influence`.

### Derive

The first recipe is difference of means. `positive` prompts exhibit the behaviour and
`negative` prompts do not. For every candidate site the direction is fitted on the
even-indexed prompts and scored on the odd-indexed ones, so a site is never chosen on the
data that produced its direction. Every candidate's score is kept, including the ones not
chosen. The edit removes the direction from the output side of one weight matrix:
`W <- W - strength * d (d^T W)`, compiled to one rank-one operation.

Deriving also prepares two matched controls at the same strength: the same removal in a
random orthogonal direction, and the same direction removed at the candidate site that
separated the prompts least.

Deriving is trusted local Python. It loads the model in this process and is not an MCP
operation. It requires a Hugging Face causal model and `[out, in]` linear weights.

### Dial

A dial measures each strength against the unedited original on the same development
cases and seeds. New dials choose a **provisional candidate from observed effects**;
confidence intervals remain available but do not decide whether a strength is worth
investigating. Confirmation remains a separate registered study.

The optional `discovery` settings default to:

```json
{"discovery": {"minimum_target_gain": 0.02, "maximum_new_failure_rate": 0.02}}
```

These are fractions: a two-percentage-point observed target gain and at most 2% newly
broken regression cases. A regression case is newly broken if it passed in the original
and failed after editing in **any** measured seed. Fixes on other cases or other seeds
cannot hide it. These are configurable development heuristics, not population guarantees.

Selection prefers the longest region of adjacent eligible tested strengths, then the
best worst-seed target gain, mean gain, and smaller absolute strength. Failed measurements
and crossing zero split regions. Untested strengths inside a numeric range are unknown.
The requested strengths, metrics and selection rule are recorded with the suggestion.

The result explains its suggestion and next step: test neighboring strengths, repeat
sampled seeds, inspect regressions, revise the direction, or plan confirmation. Greedy
single-seed runs are not automatically asked for redundant seeds. Operator nomination
keeps the original suggestion visible. Nothing in a dial establishes current support.

Before spending compute:

```sh
nrly --root .nrly lever dial ENTRY dial.json --dry-run
nrly --root .nrly lever dial ENTRY dial.json
nrly --root .nrly lever page REVISED_ENTRY review.html
nrly --root .nrly lever referee REVISED_ENTRY referee.json holdout.json --dry-run
```

Dry runs load neither models nor execution workers and do not seal the holdout. They
report planned generation runs, one identity check, case executions, token budgets and
time ceilings. Ceilings are not predictions. Confirmation estimates also show whether
unchanged regression outcomes could satisfy the registered tolerance at the planned
sample size. This is a precision illustration, not a power guarantee. Final model,
runtime and study admission still happen during execution.

Python uses `plan_dial` and `plan_referee` from `nrly.lever_planning`. CLI and Python share
these operations. Historical dial records remain byte-stable; their old selection is
retained. Explicit `build_dial(discovery=None, ...)` exists for historical replay only.

### Explore a saved dial

Try the [offline Qwen example](validation/dial-refinement/explorer.html) or generate it
from the installed package. Open the HTML file locally in a browser.

```sh
nrly lever explore --example --page explorer.html
```

Select **One more loss**. The suggested strength moves from 3 to 3.5. Target passes go
from 4 to 6 out of 24, at the cost of one newly broken case among 16 regression cases.
Now switch to **Higher gain**. At a ten-point gain requirement and the recorded loss
limit, only strength 3 qualifies. These are different decisions about the same measured
outputs. No model runs and no entry changes when switching rules.

To explore your own dial, substitute the `entry_id` returned by `lever dial`. Use the
same `--root` that holds your experiment. Choose a new filename for each export.

```sh
nrly lever explore ENTRY --min-gain-pp 5 --max-broken-pct 0 --page review.html
nrly lever explore ENTRY --save-dial measurements.json
nrly lever explore --dial measurements.json --min-gain-pp 5 --full
```

The CLI takes percentage points of target improvement and a percentage of regression
cases. The JSON and Python rules use fractions. A 2% cap on 16 cases permits zero
losses. **One more loss** increases the number of permitted cases by exactly one.
**Higher gain** tries successively stricter limits and favors the first that changes
the suggestion or next step. The frontier marks strengths for which no measured
alternative improves gain or reduces losses while doing as well on the other measure.
The selector also considers adjacent strengths and performance on the worst seed.

`--full` returns the `dial-exploration` contract with each exclusion reason and
alternative rule. `--save-dial` writes the recorded aggregate `dial` with its original
limits and nomination, including any override. The recipient can explore it offline.
Neither file contains prompts, expected answers, model outputs, or local run handles.
Pages for local entries include the model and lever name. Standalone measurements do
not authenticate authorship or grant access to the underlying evidence.

### Investigate a measured strength

```sh
nrly investigate ENTRY --strength 3.5 --page behavior.html
nrly investigate ENTRY --strength 3.5 --baselines --trace --dry-run
```

Choose a strength present on your dial or omit the flag for its nomination. The
[behavior debugger](investigation.md) checks whether a formatter recovers the same
gains and flags changed answers that still fail. Add `--show-answers` only for a
private review. The recorded nomination and subsequent referee are unchanged.

### Check how much one example matters

```sh
nrly lever influence ENTRY
nrly lever explore ENTRY --with-influence --page sensitivity.html
```

Nrly verifies the local runs and rebuilds the original measurements. It then leaves
out each development case in turn across every arm and seed, including the baseline.
The report separates changes to the suggested strength from changes to the next
action. It compares the algorithm's suggestion even when an operator picked another
strength. The CLI lists up to 12 influential positions, counted from 1 in the input
array. The page shows counts only. Keep all the cases when continuing the experiment.
This descriptive check neither confirms an effect nor estimates a probability of success.

The check requires at least two cases per role. It accepts up to 128 planned runs,
50,000 planned case executions and 64 MiB of saved run records. Legacy bootstrap
verification is limited to eight million draws. The bundled example includes
precomputed results for its displayed presets. Custom limits with no matching saved
check show only the measured tradeoffs. For a local entry, `--with-influence` computes
the checks for every displayed rule. The same threshold flags work with `lever influence`.

### Extend a local dial

```sh
nrly lever refine ENTRY --neighbors --dry-run
nrly lever refine ENTRY --neighbors
nrly lever refine REVISED_ENTRY --add-strength 2.75 --add-strength 3.25 --dry-run
nrly lever refine REVISED_ENTRY --add-seed 23 --dry-run
```

Use the same model cache for execution, for example `nrly --model-cache .cache/models
lever refine ENTRY --neighbors`. No request file is needed. The dry run reports
the extra work first and includes a fresh sweep estimate for comparison. Each seed
added to a sampled experiment needs its own baseline and every strength. Repeating
greedy decoding can produce identical outputs.

`--neighbors` uses the recorded nomination, including an operator override. It bisects
the gaps to adjacent requested strengths on the same side of zero. Toward zero it
uses the unedited baseline if necessary. At the outer edge it extends by the same
half-step, capped at magnitude 16. An explicit `--add-strength` works even when the
dial found no candidate. New measurements produce a child entry with a new selection.
The parent retains its evidence. A what-if rule on the explorer page is never silently
adopted by refinement.

New dials commit to a local receipt identifying completed development measurements.
Reuse verifies bundles, the exact model and program, case order and scoring, generation
settings, seeds, runtime identity, and per-run budgets. Adding measurements requires
the original runtime. An extension retries missing pairs. Use
`nrly lever refine ENTRY --retry-missing` to retry only those pairs on a partial
revision. If no strength completes, the runs remain in the store but there is no
new revision to resume from. Start again from the last usable entry.

For explicit request files, `nrly lever dial ENTRY extended.json --reuse --dry-run`
checks the same inputs. Keep the prior strengths and seeds. Only additions and changes
to the discovery thresholds are allowed. A fully reusable request can create a new
revision with changed limits without launching a model. A standard dial without
`--reuse` always measures afresh. Repeated use of saved results adds no independent evidence.

Refinement and influence require the local plan, receipt, and verified run bundles
for an unrefereed entry. Earlier dials and exported entries remain readable. If those
files are absent, run a fresh development dial from a local derivation. Historical
dials without individual loss counts still have the original `lever page` view.
Referee studies always use their own measurements.

See the [reproducible Qwen run](validation/dial-refinement/README.md) for a complete
example starting from the public inputs. The Python entry points are
`nrly.exploration.explore_dial`, `nrly.dial_influence.analyze_influence`, and
`nrly.refinement.refine_dial`.

### Referee

The referee builds one study for the nominated edit: the original, a repeated no-op, every
planned control, every registered comparator, and the candidate, on development cases and
then once on the sealed holdout. One candidate, no search. The study's assessment decides
the status. If the development attempt does not complete, the attempt stays in the study
ledger and the entry keeps its status.

A replication must come from a runtime with no recorded verdict for the entry, and is
refused before any model runs otherwise.

### Legend

nrly does not train or host feature dictionaries. A legend reads one decoder matrix from
an existing public dictionary, by ranged request, and lists the features nearest the
lever's direction with their cosines and the share of the direction they explain. The
dictionary is pinned by repository, exact revision and the SHA-256 of the tensor bytes.

A legend is always pencil. Published comparisons show dictionary features are not
reliably the best editing directions, so a legend is never evidence of an effect. Labels
are fetched from Neuronpedia only on request and are recorded with their source.

## The referee core (study schema 0.3)

These are opt-in. Study schemas 0.1 and 0.2 behave as before.

| Field | Meaning |
| --- | --- |
| `truncation: "fail"` | An output cut off at the token limit is a scored failure, and reports include finish counts. The default leaves truncation unscored. Scorer version `nrly-scorers/3`. |
| `inference` | A registered rule: family confidence level and regression margin. New rules default to finite-sample v2; v1 retains bootstrap settings for replay. |
| comparator `kind: "generation"` | The unedited model under different decoding settings, for example thinking disabled or a repetition penalty. |

Under an inference rule, **cases are the independent unit**. Each case contributes its
mean paired difference across seeds. Version 2 uses finite-sample empirical Bernstein
bounds with a family error budget across both roles and every registered reference.
A candidate must improve targets over every reference and satisfy the declared regression
margin against the original. The sign test is descriptive in v2.

Six cases per role remains the admission minimum, not a claim of adequate power. Constant
observations retain uncertainty. A zero regression margin cannot be established by any
finite sample of unchanged outcomes under these bounds. At alpha 0.05 with four references,
even all-zero regression differences need 1,509 regression cases to meet a 2% margin.
The [evidence policy](evidence-policy.md) explains assumptions, costs and migration.

`nrly lever assess ENTRY --export DIRECTORY` writes a separate immutable assessment without
changing the entry. `nrly lever list --standing contested` filters current standing;
`--status inked` still filters historical marks. New map pages lead with current standing,
keep the original verdict separately and never thicken ink based on runtime counts.
Historical v1 support requires new evidence under the current policy; changing a version
string is not a valid upgrade. Assessments advise research use only, never deployment.

`no_change` means no supported target effect with regressions preserved. It is not an
equivalence claim.

## Portable patches

`nrly patch export RUN DESTINATION --portable` writes a package that pins the checkpoint
(`model_id`, revision, dtype, weights digest) and carries no runtime fingerprint.
`nrly patch run` on such a package first loads the model here to learn the local runtime,
refuses if the weights differ, binds the operations to the local fingerprint, then runs.
The earlier package format is unchanged and still pins one runtime.

## Boundaries

- The map is a local store. There is no hosted registry, signing, or publisher identity.
  A digest shows content has not changed; it does not show a claim is true.
- The holdout boundary is enforced by the application, as for every study. A filesystem
  owner can read it.
- One recipe kind and one edit kind exist. Additive steering, input-side removal,
  multi-site derivations, tied or quantized weights, and merged-checkpoint export are not
  implemented. Whether a lever survives quantization or fine-tuning is untested.
- Site selection uses held-out separation of prompt activations, which is a correlational
  score. The dial and the referee are the causal tests.
- Generation runs one prompt at a time in a fresh worker per run. Large benchmarks are
  slow.
- The map page excludes prompt text and case content. Exported lever bundles include the
  recipe's contrast prompts; share them accordingly.

See the [recorded acceptance](validation/lever-qwen/README.md) for what was actually
measured on a real model.
