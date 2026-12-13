# Exploring and extending a real Qwen dial

On December 12, 2026, we extended a five-strength Qwen3-0.6B experiment by two
strengths. We also started from a separate local store, derived the direction again,
and ran the full seven-strength sweep from scratch. **All 320 sample records matched**
after excluding elapsed time. The extension needed 80 new case executions instead of
320, a 75% reduction in generation work for this follow-up. Both paths still loaded
the model to check the runtime. We did not benchmark elapsed time.

[Open the offline explorer](explorer.html) and switch from **Recorded rule** to
**One more loss**. The most useful discovery was a concrete tradeoff.

| Strength | Correct single-letter answers | Correct capital answers | Newly broken capital answers |
| --- | ---: | ---: | ---: |
| Original | 1 / 24 | 7 / 16 | — |
| 2.5 | 3 / 24 | 7 / 16 | 0 |
| 3 | 4 / 24 | 7 / 16 | 0 |
| 3.5 | 6 / 24 | 6 / 16 | 1 |

The 2% loss limit permits zero losses in 16 regression cases. At that limit, the
algorithm preferred strength 3. Allowing one loss (6.25%) moved the suggestion to
3.5 and made it more sensitive to the particular cases. Leaving out one case at a
time changed the suggested strength on 3 of 40 checks under the recorded rule and
15 of 40 under the relaxed rule. These are descriptive counts over the same data.
No cases were removed from the actual experiment.

The [follow-up investigation](../investigation/README.md) traces the five new
passes at strength 3.5 and compares them with simpler alternatives.

The [original sweep](initial.html) also shows why a follow-up was useful. At a
five-point target gain floor, only strength 3 qualified. After testing its neighbors,
[the same five-point rule](refined.html) admitted 2.5 and 3. At the default
two-point floor, omitting case 15 in the original sweep changed the next action
even though the suggestion stayed at strength 3.

## Evidence and limits

These are fresh development measurements on public, authored cases from the
[Qwen validation script](../../../scripts/validate_lever_qwen.py). Both derivations
selected the layer 5 MLP output projection from 28 candidate sites on the pinned
[Qwen checkpoint](../../../recipes/qwen-model.json). Each run used BF16, eager attention,
an RTX 5090, greedy decoding with seed 0, and eight new tokens at most. Reaching the
token limit counted as a failure. The same 40 examples were used for every strength.
No holdout, prompt comparator, or new referee verdict was involved. The effects
remain exploratory and the absolute target pass rates are low.

| Evidence | What to inspect |
| --- | --- |
| [Comparison](comparison.json) | Source identities, reuse decisions and SHA-256 digests of matched samples for each arm |
| [Original dial](initial-dial.json) and [case sensitivity](initial-influence.json) | Baseline plus five measured strengths, tested under four discovery rules |
| [Expanded dial](../../../src/nrly/examples/qwen-dial.json) and [case sensitivity](../../../src/nrly/examples/qwen-influence.json) | Seven measured strengths and the four rules bundled with the installed example |

The two stores shared no generation run IDs. We checked each run against its local
receipt and manifest, matched the experiment specifications and model identities,
and compared the full sample data except `elapsed_ms`. This comparison includes
answer text, finish reasons, token counts and weight evidence. The two aggregate
dials matched except for the receipt digest, which commits to each store's own
execution history. Only aggregates and identifiers are published here.

## Reproduce

From the checkout in the pinned environment, follow the
[model setup](../../workbench-reference.md#real-model) first. The public script
can also prepare the inputs without loading any model.

```sh
python scripts/validate_lever_qwen.py --prepare-only --output .nrly-inputs
nrly --root .nrly-example --model-cache .cache/models lever derive .nrly-inputs/derive.json
nrly --root .nrly-example --model-cache .cache/models lever dial DERIVED .nrly-inputs/dial.json
nrly --root .nrly-example lever influence INITIAL
nrly --root .nrly-example lever refine INITIAL --neighbors --dry-run
nrly --root .nrly-example --model-cache .cache/models lever refine INITIAL --neighbors
nrly --root .nrly-example lever explore EXPANDED --with-influence --page expanded.html
```

Substitute the returned entry IDs for `DERIVED`, `INITIAL`, and `EXPANDED`. For
the fresh comparison, derive again in a separate store and supply a copy of
`dial.json` with strengths `[0.5, 1, 1.5, 2, 2.5, 3, 3.5]`. Use the standard
`lever dial` command without reuse. Compare the JSON from `lever explore ENTRY
--save-dial FILE` after excluding `receipt_digest`. Results can vary across runtimes.

For the offline walkthrough alone, run `nrly lever explore --example --page explorer.html`.
The [lever guide](../../levers.md#explore-a-saved-dial) explains thresholds, retries,
and which actions require a local receipt.
