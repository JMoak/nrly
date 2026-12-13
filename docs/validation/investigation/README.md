# What changed when Qwen started following the format?

December 13, 2026 · [Open the offline report](findings.html) · [Inspect the recorded results](../../../src/nrly/examples/qwen-investigation.json)

We investigated the layer 5 MLP output edit at strength **3.5** on the
[expanded Qwen dial](../dial-refinement/README.md). This is the alternative exposed
by allowing one regression. The recorded nomination remains **3**. The original
dial, scores and model files were left unchanged.

## What the target score missed

| Intervention | Correct letters out of 24 | Correct capitals out of 16 | Newly failing capitals |
| --- | ---: | ---: | ---: |
| Original | 1 | 7 | 0 |
| Edited at 3.5 | 6 | 6 | 1 |
| Original with deterministic formatter | 13 | 7 | 0 |
| Original with stricter instruction | 16 | 2 | 5 |
| Original with 16 tokens instead of 8 | 1 | 7 | 0 |

The formatter recovers each of the five newly passing letters directly from the
unedited answer. On every measured strength and the original, the **same 13 target
positions** pass after formatting. The formatter uses only a complete, uniquely
labeled option echoed from the user prompt. Eleven targets hit the token limit on
both original and edited runs. Raising the original limit to 16 left eleven targets
truncated. Truncation still counts as failure.

Open case 30 to compare `Egypt's capital is Cairo.` with `Egypt`. Case 40 changed
from `Cuba's capital is Havana.` to `Cuba`. Both pairs scored fail → fail under
the one-word rule. They lost the literal expected answer. By contrast, case 28
changed from `Madrid` to `Spain's capital is Madrid.`, a new strict failure that
retains the expected answer. The stricter prompt broke cases 26, 28, 31, 32 and 33.
The **Baseline losses** filter groups those cases for inspection.

## What the model probes showed

The target gains were cases 4, 11, 14, 15 and 20. All five expected answers
tokenized as one token. We measured the raw probability of that token given the
prompt, then the total probability of configured end tokens after supplying the
correct letter. Each row below is the arithmetic mean over those five selected
cases.

| Probe | Correct token | Stop immediately after it |
| --- | ---: | ---: |
| Original | 99.19% | 7.02% |
| Edit at 3.5 | 99.41% | 70.03% |
| Random orthogonal direction at the same site | 99.01% | 19.71% |
| Same direction at the least separating site | 98.98% | 14.36% |

The letter ranked first in every original and edited probe. Stopping probability
rose in all five edited probes, and exceeded both controls in each. On this
selected subset, stopping behavior is the stronger explanation for the score
gain. We also probed the three regression cases above. Multi-token references
are excluded from the single-token comparison.

## Provenance and scope

This is one Qwen3-0.6B checkpoint, BF16, eager attention, greedy decoding, seed 0,
thinking disabled, on the local RTX 5090. The public authored inputs come from
[the Qwen validation script](../../../scripts/validate_lever_qwen.py). The source
entry is the incremental `expanded_entry` in [the previous comparison](../dial-refinement/comparison.json).
The investigation verified all eight source arms, including the unedited arm.
It ran two new unedited comparisons across 40 cases and 32 teacher-forced
forwards across eight selected cases, grouped by prompt length into 12 workers.
All 14 new runs matched their planned specifications and recorded runtime.
Each probe includes the change in the 1,024-element activation at the last
prompt token of the selected module.

These descriptive results use the same development data that selected the
examples. There is no new holdout, no estimate of generalization and no evidence
that a particular internal pathway is necessary. The formatter changes output
after generation. The stricter prompt changes the input. Both alternatives must
be evaluated against the application's actual constraints.

## Reproduce

Run `nrly investigate --example --page findings.html` anywhere with nrly installed.
It reads the bundled JSON without executing a model. For fresh work, reproduce the
[expanded dial](../dial-refinement/README.md#reproduce) first. Substitute its returned
ID for `EXPANDED` and choose a new HTML filename.

```sh
nrly --root .nrly-example investigate EXPANDED --strength 3.5 --baselines --trace --dry-run
nrly --root .nrly-example --model-cache .cache/models investigate EXPANDED --strength 3.5 --baselines --trace --show-answers --page review.html --full
```

The example includes public answer previews by design. Omit `--show-answers` for
private data. See the [investigation guide](../../investigation.md) for the exact
work limits and interpretation of each reading.
