# Investigate a weight edit

The behavior debugger compares a recorded edit with the unedited model on exactly
the same development cases. It keeps the task score, the answer text and the model
probabilities separate. You can start with a real [Qwen investigation](validation/investigation/README.md)
on a machine without a model or GPU.

```sh
nrly investigate --example --page findings.html
```

Open the HTML locally. Expand case **4**. The unedited model answered `B) yellow`
and the edited model answered `B`. The probability of choosing B barely moved.
The probability of stopping after it changed sharply. Expand case **30** to see
why two failing answers can deserve very different attention.

## Inspect your own dial

Use the entry ID returned by `lever dial` or `lever refine` and the same global
`--root` that holds its local receipt. A derived entry without measurements, a
standalone aggregate dial and a refereed revision cannot supply this evidence.
Use the original development revision if you already ran the referee.

```sh
nrly investigate ENTRY
nrly investigate ENTRY --strength 3.5 --page findings.html
nrly investigate ENTRY --strength 3.5 --case 4 --case 30 --show-answers
```

The default is the recorded nomination. You can examine any fully measured
strength. This does not nominate it. If there is no nomination, supply a strength.
Case positions are one-based. Select up to 12 distinct positions. This focuses the
preview and probes while keeping the full comparison population intact.

By default the output omits prompts, case IDs, answer keys, generated text and local
run IDs. It includes parameter names, digests, positions and counts. **Only use
`--show-answers` on a private screen or in a private file.** It includes the first
512 characters of each displayed output and expected answer. Treat generated text
as potentially sensitive. The bundled example uses public, authored tasks.

The offline analysis verifies the plan, receipt, run bundles, runtime, scoring
policy and reconstructed dial before comparing outcomes. The same resource bounds
as [influence analysis](levers.md#check-how-much-one-example-matters) apply.
The preview prioritizes up to 80 observations, starting with lost references and
new failures. One observation is a case paired on one seed. Repeated seeds are
counted separately here and do not create independent cases.

### Interpret the changes

- **New pass or failure** uses the original scorer and truncation policy.
- **Format recovered** means a new pass was also recoverable from the original
  answer by a deterministic transformation. For a multiple-choice adapter, the
  complete trimmed output must exactly echo a unique option line such as
  `B) yellow` from the last user message. The formatter returns the registered
  label without seeing the correct answer. The existing scorer evaluates it.
  Already valid labels, incomplete responses and ambiguous options are left alone.
- **Expected text lost** flags two finished failures on a plain exact-match task.
  The expected text (up to 256 characters) was present at word boundaries before
  and absent afterward. This case-sensitive check cannot establish factual
  correctness, negation or paraphrase. Inspect the answers manually.
- **Hit limit twice** flags the same case and seed truncating both times.
  No truncated, failed or unscored case can turn into a formatter success.

The formatting table compares the actual target pass sets across strengths.
Identical totals can hide exchanges between cases. A zero in **Different** means
the paired pass sets agree with the formatted original.

## Spend model time deliberately

Only `--baselines` and `--trace` request new model work. They work independently or
together on a Hugging Face development dial. Preview the work first.

```sh
nrly investigate ENTRY --strength 3.5 --baselines --trace --dry-run
nrly --model-cache .cache/models investigate ENTRY --strength 3.5 --baselines --trace --page review.html
```

**Baselines** run the unedited model twice per recorded seed on all cases. One
appends ` Reply with the answer only, no other words.` to the final user message.
The other keeps the original prompt and doubles the output limit, capped at 32,768
and the per-run budget divided by case count. If that leaves no increase, omit
`--baselines` or create a dial with sufficient budget. Compare losses as well as
target passes. A generic suffix may be a poor fit for some tasks.
Select **Baseline losses** to find previously passing regression cases lost by
either alternative in the preview. Expand a row to compare the prompt and longer
decoding results for that exact case and seed.

**Trace** selects up to 12 distinct positions with an expected answer, prioritizing
lost references, new failures and newly passing answers. Use `--case` to choose
positions yourself. Each probe supplies the expected text as a continuation on
the same prompt. A worker measures the original, the selected edit and each
available matched control (random orthogonal direction or alternate site) in
separate runs. Cases with equal prompt lengths share a worker for that arm.

| Reading | Meaning |
| --- | --- |
| First token | Raw probability and, in JSON, rank of the first expected token |
| Stop | Probability mass on all distinct configured end-of-sequence IDs immediately after the entire supplied answer |
| Δ act. | L2 distance from the original activation at the edited module's final prompt position |
| Log P | Sum of token log probabilities over the supplied answer, excluding the stop token |

Probes use the first recorded seed once per position and arm. Teacher forcing has
no sampling. Raw probabilities precede decoding filters and penalties. An
activation change alone cannot establish a causal pathway. The automatic summary
compares means on traced single-token target gains, counting each position once.
Selection after observing the outcomes makes this exploratory.

This trace supports a single site, a full activation vector up to 4,096 elements,
and nonempty expected text up to 4,096 characters and 128 tokens. The original
per-worker budgets still apply. Every new run pins the original runtime and stays
in the local store. There is no model execution on a dry run. The time ceiling is
the sum of per-run budgets, not a forecast. Repeating live flags schedules new work.

## Save a selection or export evidence

```sh
nrly schema investigation-request
nrly investigate experiment.json --page investigation.html
nrly investigate ENTRY --full
nrly schema investigation
```

Here `experiment.json` is a selection of an existing dial. Replace the placeholder
with your 64-character entry ID. The selection cannot opt into execution or answer
disclosure.

```json
{"entry_id":"YOUR_LOCAL_DIAL_ENTRY_ID","strength":3.5,"positions":[4,30]}
```

Use `--full` for the versioned JSON report, including run and specification digests.
Combine it with `--page` to retain the complete evidence and HTML from one execution.
The report never updates a study, changes scores or opens a holdout. Use
[the referee](levers.md) for a separate registered confirmation.
