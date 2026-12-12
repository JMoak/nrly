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
| Dial | `nrly lever dial ENTRY REQUEST` | Runs the edit at each strength on development cases through the ordinary isolated runner | Exploratory dose-response; nominates one strength or none |
| Nominate | `nrly lever nominate ENTRY STRENGTH` | Operator override when the dial finds no working window | None; the recorded dial keeps its window, so the override is visible |
| Referee | `nrly lever referee ENTRY REQUEST HOLDOUT` | Operator-only. A registered study on a sealed holdout for exactly the nominated edit | An immutable verdict plus current standing and research usage advice |
| Legend | `nrly lever legend ENTRY REQUEST` | Names the direction from an inherited dictionary | Pencil-only hypotheses with attribution |
| Map | `nrly lever map FILE.html` | Writes the offline map page | No new evidence; aggregates only |

Also: `show`, `history`, `list`, `page`, `export`, `import`, and
`referee --replication` to repeat an existing verdict on another runtime. Every revision
is a new content-addressed entry that names its parent; nothing is rewritten.

Request schemas are available from `nrly schema lever-derive-request`,
`lever-dial-request`, `lever-referee-request`, `lever-legend-request`, `recipe`, and `lever`.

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
