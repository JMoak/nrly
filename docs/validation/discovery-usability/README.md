# Discovery usability iteration

This iteration makes a small development experiment produce a candidate and an actionable
next step without treating that suggestion as confirmation. The confirmation policy and
historical evidence remain unchanged.

## What changed

- Discovery defaults to an observed target gain of at least 2 percentage points and at most
  2% newly broken regression cases. These are configurable development heuristics, not
  population guarantees. A loss in any measured seed counts; gains elsewhere cannot cancel it.
- Selection prefers adjacent eligible tested strengths, then the best worst-seed target
  gain, mean gain and smaller edit. Missing measurements and crossing zero break a region.
- The review leads with a provisional candidate and next action: repeat seeds, measure
  neighboring strengths, plan confirmation, inspect regressions or revise the direction.
  Operator overrides preserve the original suggestion and remain visible.
- Dial and referee `--dry-run` report generation runs, case executions, token and time
  ceilings before execution. Confirmation planning also explains the current policy's
  regression precision requirement. These are static estimates, not runtime predictions
  or complete study admission. Planning loads no model, seals no holdout and writes no store.

The preceding confidence-gated dial remains available for legacy reconstruction with
`discovery=None`. Existing records retain their identities. Current statistical intervals
remain visible even when discovery suggests a candidate.

## Existing real-model outputs, reanalyzed

Both examples use saved Qwen3-0.6B development outputs: 40 cases, one greedy seed and five
tested strengths, plus an unedited baseline. No new Qwen inference or confirmation was run.
The before column reconstructs the preceding v2 confidence-gated selection over those same
outputs. The after column applies the new discovery policy.

| Saved experiment | Before | After | Suggested next action |
| --- | --- | --- | --- |
| `lever-qwen-2` | No candidate | Strength 3, four eligible tested strengths | Plan fresh confirmation |
| `lever-qwen-3` | No candidate | Strength 3, one eligible tested strength | Test neighboring strengths |

For the first example, strength 3 changes observed target passing from 4.2% to 16.7%, with
zero newly broken cases among 16 regressions. Its confidence intervals remain wide; this
does not establish a useful general weight edit. The exported reviews are provisional
development reanalyses, not replacements for the original held-out results. The original
stores were not modified. Each work plan estimates 6 generation runs and 240 case executions,
plus one identity check; generating that estimate executes none of them.

- [Comparison and source identifiers](comparison.json)
- First example: [review](lever-qwen-2-review.html), [dial](lever-qwen-2-dial.json),
  [work plan](lever-qwen-2-work-plan.json)
- Second example: [review](lever-qwen-3-review.html), [dial](lever-qwen-3-dial.json),
  [work plan](lever-qwen-3-work-plan.json)

## Verification

| Check | Result |
| --- | --- |
| Full Python suite | 759 passed, 1 skipped in 316.78 seconds |
| Discovery, lever and report tests after final contract/UI refinements | 73 passed |
| Discovery tests after final dry-run and override assertions | 10 passed |
| Ruff and strict mypy | Passed; 50 source files type checked |
| Generated JSON schemas and TypeScript contracts | 34 schemas verified; contracts verified |
| TypeScript client and consumer typing | 22 tests passed; compile checks passed |
| MCP contract cases and manifest | 15 passed; manifest unchanged |
| Offline review layout | Inspected at 390px and 1360px; no horizontal page overflow |
| Publication guard | 335 publishable files checked; no findings |

The skipped Python test requires Windows symlink creation privileges. The full run preceded
the final requested-strength provenance and review-layout refinements; the targeted runs
cover those changes and overlap the full suite rather than adding independent counts.

The discovery suite executes the actual isolated PyTorch fixture backend, confirms the
known useful strength is suggested despite inconclusive statistical bounds, and checks that
the result remains unassessed. It also covers offsetting regression gains/losses, seed
variation, gaps, selection rules, invalid requests, read-only planning and immutable
operator overrides. Fixture execution proves engineering behavior, not real-model quality.

This is functional validation of a more usable discovery loop. It is not a user study or
a benchmark showing faster discovery, and it does not reduce confirmation sample costs.
Same-runtime replication support remains outside this iteration.

## Reproduce

From the repository root in the pinned environment:

```sh
python -m pytest tests/test_discovery_usability.py tests/test_levers.py tests/test_lever_report.py -q
python -m ruff check .
python -m mypy src/nrly
python scripts/generate_schemas.py --check
python scripts/generate_client_contracts.py --check
npm run test:client
npm run test:mcp:cases
python scripts/check_publication.py
```

The public tests create their own fixtures. Replaying the Qwen development comparison
requires the original local run stores, which are intentionally excluded from publication;
the checked-in artifacts expose aggregates and provenance identifiers only. See the
[lever guide](../../levers.md) for the operator workflow and the
[evidence policy](../../evidence-policy.md) for confirmation requirements.
