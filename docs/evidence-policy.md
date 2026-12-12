# Evidence, assessment, use

nrly keeps three separate objects:

1. **Recorded evidence.** Immutable runs, study plans, holdout commitments and lever
   revisions. Existing identities and original verdicts are preserved.
2. **Scientific assessment.** A deterministic view under `nrly-evidence-policy/1`, bound
   to the entry and every included verdict. Its own content hash changes with its inputs
   or policy. It can be exported independently as `nrly-lever-assessment/1`.
3. **Usage advice.** `nrly-research-usage/1` recommends continued research, resolving
   conflicting evidence, retaining the original, or a separate shadow evaluation.
   None of these authorizes deployment.

This separation fixes interpretation errors without pretending statistical uncertainty
can be engineered away. It adds a conservative inference default and an explicit version
boundary. It does not change weight kernels, model loading, the decision pilot's policy,
or the MCP tool surface, and adds no dependency.

## Current standing

Each study is assessed separately. No votes, pooled p-values, or independence claims
come from the number of runs or machines.

| Evidence under the current policy | Standing | Advice |
| --- | --- | --- |
| No held-out record | `unassessed` | Continue research |
| Only uncertain, incomplete, fixture or legacy evidence | `inconclusive` | Continue research |
| At least one supporting study; no adverse study | `supported` | Separate shadow evaluation only |
| Supporting and adverse studies coexist | `contested` | Resolve conflict; retain the original |
| A registered alternative reliably beats the candidate | `contradicted` | Retain the original |
| Evidence of target harm or regression beyond tolerance against the original | `harmful` | Retain the original |

Support is scoped to the recorded protocol. A weak or failed repeat does not refute a
stronger result. It remains visible and qualifies the claim. Evidence from different
protocols is not pooled: opposing results can indicate a scope difference, not necessarily
a failed replication. `contested` calls for investigation rather than resolving that
scientific question automatically. No map-wide error rate is claimed.

New verdicts include a comparison-context digest over the development cases, generation
settings, seeds, inference rule, controls and comparators. Exact base weights and edit
operations are already enforced by the lever entry. Equal context digests are a necessary
comparison check, not a proof that experiments are independent. Holdout commitments are
tracked separately. Equal holdout/context pairs are one evidence group, even on different
hosts. Different hashes can still conceal overlapping or dependent cases.

## Inference version 2

New `InferenceRule` objects default to `nrly-inference/2`. Cases contribute paired score
differences in `[-1, 1]`; repeated seeds are averaged *within* each case. The estimand is
the expected case difference under that registered seed schedule and task distribution.
Seeds do not multiply the sample size, and the result does not claim coverage over an
unrestricted distribution of inference seeds.

For a study with `K` registered references, the per-effect error budget is
`a = alpha / (2 K)`: two roles per reference. For `n >= 2`, empirical mean `m` and unbiased
sample variance `s²`, the interval is `m ± r`, clipped to `[-1, 1]`, with

```
r = sqrt(2 s² log(4/a) / n) + 14 log(4/a) / (3 (n - 1))
```

This follows [Maurer and Pontil, 2009, Theorem 4](https://arxiv.org/abs/0907.3740):
transform `X` to `(X+1)/2`, apply the one-sided bound to it and its complement with
`a/2` each, then transform back. A union bound covers both roles across the registered
references. Arms need not be independent of each other. The positive second term keeps
constant observations uncertain. The assessment reconstructs bounds from recorded means,
variances, counts and family size; method names and old decision flags alone are insufficient.

Target superiority requires the lower bound above zero for *every* reference. Regression
non-inferiority requires the original comparison's lower bound at least `-margin`.
Adverse evidence uses the corresponding upper bounds. The exact sign test remains in
reports for description, but does not decide v2 mean-effect claims: signs and means can
target different quantities when seed-averaged differences have unequal magnitudes.

**Assumptions and limits:** cases must be independent draws from the declared distribution;
candidate, sample size, comparators and stopping rule must be fixed before held-out
evaluation. nrly cannot establish those facts from hashes. Coverage applies to one study's
family, not to repeated studies, adaptive searches, map-wide selection, correlated
benchmark variants or generalization to a different distribution. Reusing the holdout to
choose another edit removes its role as fresh confirmation. Imported evidence is checked
for structural consistency and integrity, not authenticated as a truthful execution.

## The cost is sample size

The bounds are deliberately conservative, especially for tiny studies. Six cases per
role remains an admission floor, not a power guarantee. With alpha 0.05, four references
and every observed regression difference equal to zero, a 2% margin needs **1,509
regression cases**. A 5% margin needs **605**. These counts describe this special
zero-variance observation, not general sample-size guarantees; nonzero variance can
require more cases. A finite sample of zeros cannot establish a zero margin.

The dial remains exploratory. New dials nominate from recorded development thresholds
for target gain and newly broken cases, without requiring these confirmation bounds to
pass. Their pointwise intervals remain visible and cannot certify a selected strength.
[Dial selection and dry-run planning](levers.md#dial) explain the distinction. Operator
nomination remains available and preserves the original recorded suggestion.

Set budgets before running. Do not enlarge a holdout after seeing an inconclusive result
and then treat the same fixed-sample bound as valid optional-stopping inference.

## Compatibility and migration

Explicit `nrly-inference/1` preserves the historical percentile bootstrap and sign-test
calculation, including collapsed constant-sample intervals. Existing serialized rules
carry that version; replay does not silently reinterpret them. New optional fields are
omitted when absent so old canonical identities remain stable.

Stored `LeverEntry.status` remains the historical mark derived from the first verdict.
Current assessment is separate and considers all recorded replications. In particular,
old `struck` does not mean current-policy refutation, and old `inked` does not mean
current-policy support. Legacy records are shown as requiring fresh assessment. Changing
their version string is not a valid migration, nor is a post-hoc analysis a preregistered
confirmation. Historical bundle files and published validation reports stay unchanged.

```sh
nrly --root .nrly lever assess ENTRY
nrly --root .nrly lever assess ENTRY --export ./assessment-v1
nrly --root .nrly lever list --standing contested
nrly --root .nrly lever map ./map-current.html
nrly schema lever-assessment
```

Assessment exports refuse conflicting writes and can be validated against their exact
entry through `read_assessment`. The CLI, Python API and offline map use the same policy.
New referee responses include both the historical `status` and the current `standing`,
assessment identity and usage advice. Consumers of historical `status` should migrate
their decision displays to the current assessment. The existing MCP tool contracts remain
available; lever assessment is exposed through Python and CLI.

## Validation

`tests/test_evidence_policy.py` covers finite-sample uncertainty, adequate-sample power,
exact binomial coverage calculations, repeated-seed handling, family size, corrupt bounds,
missing references, immutable exports, legacy identity, and conflicting or inconclusive
replications. The schema-three fixture study runs actual PyTorch execution under both
inference versions, through development, nomination and sealed final evaluation.
Fixtures establish engineering behavior, never real-model quality. See the
[validation record](validation/evidence-policy/README.md) for this iteration's results.
