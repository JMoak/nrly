# Evidence-policy iteration — 2026-11-28

This iteration changes how nrly assesses evidence. It does not claim a new real-model
improvement, and no new Qwen inference was run for this validation.

## What was exercised

| Check | Result |
| --- | --- |
| Full Python suite | 744 passed, 1 skipped in 291.24 seconds |
| Policy tests after final hardening | 23 passed, including 5 cases added after the full run |
| Offline map tests after assessment changes | 18 passed |
| Ruff | Passed |
| Strict mypy | Passed, 48 source files |
| Generated schemas | 33 verified |
| Generated TypeScript contracts | Verified |
| TypeScript client and consumer typing | 22 tests passed; compile checks passed |
| MCP manifest and contract cases | 15 passed; existing manifest unchanged |
| MCP integration | 4 passed, including actual local transformer execution |
| Existing Qwen lever records | 10 validated; identities valid; original bytes unchanged |
| Browser layout | Checked at 390px and 1360px; no horizontal page overflow |
| Publication guard | 323 files checked; no findings |

The skipped Python test requires Windows symlink creation privileges. The full suite
includes the schema-three study parametrized over both inference versions: actual
PyTorch fixture execution, controlled arms, development assessment and sealed final
evaluation. The v2 small-sample result is inconclusive even though all target outputs
improve. Execution still completes successfully. Fixture success tests engineering
behavior and is never promoted to real-model support.

The final targeted run checks duplicate design identifiers, distinguishes an outperforming
alternative from harm against the original, and rejects support from incomplete or fixture
evidence. These checks were added after the full suite; the full suite was not rerun merely
to combine the counts. The 23 policy tests include the earlier policy cases as well.

## Adversarial checks

- Eight unchanged regression cases keep nonzero uncertainty. They cannot establish a
  zero regression tolerance. Repeating seeds does not increase the effective case count.
- Adequately sized synthetic studies can establish target improvement and a nonzero
  regression tolerance; the implementation does not simply reject everything.
- Exact binomial enumeration checks coverage over sample sizes 8, 64 and 256 and nine
  loss probabilities, including rare unobserved losses. This finite test grid checks the
  implementation; the conditional coverage argument comes from the cited theorem.
- A supported entry followed by current-policy evidence of harm becomes `contested`.
  An inconclusive repeat qualifies the original support without becoming refutation.
- Missing or duplicate references, inconsistent intervals and failed execution cannot
  manufacture current support. Historical boolean flags do not determine current standing.
- Immutable assessment exports validate their checksum and their relationship to the
  exact entry. Conflicting historical evidence remains available.

## Existing real-model evidence

[validation.json](validation.json) records the identities and source checksums of all ten
local Qwen lever revisions inspected. No original record or prior published report was
rewritten. Three current heads were exported as assessment-only directories, and the
[current map](qwen-map-current.html) displays one unassessed and two legacy/inconclusive
entries. The exported assessments contain aggregates and hashes, not prompts or weight
payloads. Reinterpreting existing records is not a fresh held-out experiment.

The numerical example in the JSON is deliberately constructed: with independent 3%
regression losses, a true mean change of -3% violates a 2% tolerance, yet eight observations
contain no loss with probability `0.97^8 = 78.37%`. The old percentile bootstrap certifies
non-inferiority on that all-zero event. The v2 interval does not. This illustrates a failure
mode; it is not a measured Qwen failure rate.

The cost is explicit: at alpha 0.05 with four references, all-zero observed regression
differences need 1,509 cases for a 2% tolerance, or 605 for a 5% tolerance. Nonzero variance
can require more. Independent sampling, a fixed plan and an untouched holdout remain
assumptions; test success does not prove them.

## Reproduce

From the repository root, using the pinned environment:

```sh
python -m pytest -q
python -m pytest tests/test_evidence_policy.py tests/test_lever_report.py -q
python -m ruff check src tests scripts
python -m mypy src/nrly
python scripts/generate_schemas.py --check
python scripts/generate_client_contracts.py --check
npm run test:client
npm run test:mcp
python scripts/check_publication.py
```

The Qwen source records live in ignored local experiment stores, so their reassessment is
not reproduced by the public test suite. The public JSON preserves their identity and
integrity checks without shipping those private stores. Source assumptions, migration
rules and the statistical derivation are in [the evidence policy](../../evidence-policy.md).
