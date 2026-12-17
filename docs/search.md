# Is a weight edit worth testing?

```sh
nrly lever search --example
nrly lever search --example --case 7
nrly lever search --example --case 17
```

These commands read a recorded Qwen3-0.6B experiment offline. Case 7 is the
one ticket the selected edit got right and every tested simpler option missed.
Case 17 shows how appending instructions can break an unrelated workflow.
The public example contains authored inputs and outputs. Its local dial handles
belong to the original workspace.

## What happened

We tried six MLP output projections at strength 3. The original and the selected
edit both routed 7 of 8 tickets on discovery. Layer 5 tied several other edits
and was first in recipe order among the equally ranked candidates. It also had
the largest activation separation. These data cannot distinguish the two
selection methods.

| Strategy | New tickets correct | Exact copies correct |
| --- | ---: | ---: |
| Original | 10 / 16 | 9 / 10 |
| Original with an exact option formatter | 11 / 16 | 9 / 10 |
| Prompt appended to every request | 14 / 16 | 0 / 10 |
| Layer 5 edit | 13 / 16 | 9 / 10 |
| Random direction at layer 5 | 10 / 16 | 9 / 10 |

The edit gained three answers over the original and lost none. One gain was
an exact option echo the formatter could recover. A prompt recovered another.
On “Where do I mail an unwanted gift?” only the edit answered **D, Returns**.
The prompt repeated its own instructions after the requested code and ran out
of tokens on every copy task. A different prompt or token budget could change
the outcome. The [recorded report](../src/nrly/examples/qwen-search.json)
covers 12 generation runs, 216 case executions and 634 generated tokens.

**Decision — keep the original.** We required an absolute gain of 10 percentage
points on both development splits and zero newly broken copy cases. The
discovery tie matters, even though the fresh result looks promising. The
validation labels are visible development data. Use separate examples for a
registered study.

## A follow-up with fresh examples

We kept the selected layer and strength, wrote 32 new tickets and 14 new copy
requests, and routed the same prompt suffix only to multiple-choice tasks.
The copy workflow stayed intact. This follow-up was designed after the first
results, so it remains exploratory.

| Strategy | Discovery tickets | Validation tickets | Validation copies |
| --- | ---: | ---: | ---: |
| Original | 8 / 16 | 10 / 16 | 8 / 8 |
| Original with formatter | 13 / 16 | 12 / 16 | 8 / 8 |
| Scoped prompt | 13 / 16 | 11 / 16 | 8 / 8 |
| Raw layer 5 edit | 12 / 16 | 11 / 16 | 8 / 8 |
| Layer 5 edit with formatter | 13 / 16 | 11 / 16 | 8 / 8 |
| Random direction with formatter | — | 12 / 16 | 8 / 8 |

**Decision — test the formatter.** It gained five answers on discovery and
two on validation, without changing any previously correct copies. With
formatting held constant the edit added zero validation wins and lost one.
The [follow-up report](validation/search/qwen-follow-up.json) covers 7 runs,
162 case executions and 406 generated tokens. Both experiments used the same
small model, greedy decoding and authored examples. A two-answer difference
can disappear on another sample.

Try the same formatter in a Python application without supplying an answer key,
loading a model or importing PyTorch.

```python
from nrly.formatting import format_choice_output

prompt = "A) Returns\nB) Delivery"
answer = format_choice_output(prompt, "A) Returns", labels=["A", "B"], finished=True)
assert answer == "A"
```

Pass the last user message and the labels displayed to the model. Use
`finished=True` only for a normal completion. Reject incomplete outputs
separately. The helper leaves them unchanged. A wrong option stays wrong.

## Run a search from the checkout

Use a trusted, already cached checkpoint. The included generator uses the
[pinned Qwen model](../recipes/qwen-model.json) with CUDA and BF16. Use the same
Python environment for the generator and CLI. The global options come first.

```sh
python scripts/prepare_search_qwen.py routing.json
nrly --root .nrly-routing --model-cache .cache/models lever search routing.json --dry-run
nrly --root .nrly-routing --model-cache .cache/models lever search routing.json
nrly --root .nrly-routing lever search routing.json --verify SELECTION_DIGEST
nrly --root .nrly-routing lever search routing.json --verify SELECTION_DIGEST --case 7
nrly --root .nrly-routing investigate CANDIDATE_ENTRY --strength 3 --page behavior.html
```

For the follow-up, generate a second request with
`python scripts/prepare_search_qwen.py follow-up.json --follow-up` and use that
file in the search commands.

Substitute the printed `selection_digest` and `candidate_entry`. Verification
reads the original request, immutable plan and selection, dial receipts and run
bundles. It recomputes the scores, ranking and decision without generating new
outputs. This checks local consistency. Someone with write access to the entire
workspace can replace records. Keep the original digest separately.

Use `--full` to see every strategy, the run digests and each site's dial handle.
The debugger shows the raw discovery dial. A search can select a formatted
variant, or a different strength from the dial's own suggestion. Pass its
strength explicitly. `--case` is a one-based **validation** position. It
deliberately prints that case's inputs, expected answer and model outputs.
Other reports omit case content. Keep the workspace private.

## Design your own comparison

Start with `routing.json` and the [request schema](../schemas/lever-search-request.schema.json).

1. Choose a behavior your application can score. Name every candidate parameter
   and its observed module in `recipe.sites`. Each site gets its own
   difference-of-means direction. Contrasts are observed once across all sites.
2. In `dial.cases`, give at least two scored targets and two regression cases
   the split `discovery`. Set strengths, seeds, generation limits and thresholds
   before running. Use one seed for greedy decoding. Repeated samples from a
   single case share that case.
3. Put separate scored examples of both roles in `validation` with split
   `validation`. Keep IDs and prompts distinct across the recipe and splits.
   nrly rejects exact overlaps including prompted variants. Check for paraphrases
   and duplicated task templates yourself.
4. Supply a competitive `prompt_suffix`. Set `prompt_scope` to `multiple_choice`
   when the application can identify those tasks before inference. Otherwise
   the suffix applies to every input. The router never sees expected answers
   or target/regression roles. Set `allow_formatter` to false if postprocessing
   is unavailable. The formatter can only reduce a complete, uniquely echoed
   multiple-choice option to its label. It cannot rescue a truncated answer.
5. Run `--dry-run` first. The estimate includes shared baselines and an upper
   bound for validation. The activation-selected comparison is skipped if the
   site matches. Fitting, model loading and tokenization have separate costs.
   Every run must finish with complete scores. Partial runs remain local and
   cannot produce advice.

## Read the decision

A regression case counts as newly broken if any original pass becomes a failure
at the same seed. Fixing another case cannot cancel it. The rate divides by
all regression cases. Discovery ranks candidates within this cap by target
passes, then fewer losses, original over prompt, raw output, smaller absolute
strength and finally evaluation order. If all edits exceed the cap, the least
damaging one is kept for diagnosis only.

nrly freezes one edit and one simpler option before validation. The latter is
selected from original and prompted outputs, including permitted formatting.
No validation result can change the selection.

- **`test_edit`** requires an eligible edit with the minimum gain over both
  original and frozen alternative on both splits, plus the same gain over a
  matched random direction on validation. The random control uses the same
  site, strength and formatting, with a single orthogonal direction from seed 0.
- **`test_alternative`** means the simpler option cleared both splits against
  the original while the edit missed a requirement.
- **`keep_original`** includes ties and missing regression coverage. If the
  original passed no regression checks on either split, improve that coverage.

`edit_only` and `alternative_only` count paired target observations. The net
gain is their difference divided by the number of target observations.
`unique_edit_wins` excludes wins recovered by **any** measured simple option,
including ones outside the regression cap. `unique_positions` lists up to
12 distinct positions. Check the random control separately. A passing search
is a reason to collect independent evidence. It never changes the checkpoint,
promotes a lever, or opens a sealed holdout.
