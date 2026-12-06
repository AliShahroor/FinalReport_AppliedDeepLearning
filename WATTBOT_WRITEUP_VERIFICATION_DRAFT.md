# WattBot 2026 Verification Writeup Draft

> Draft only. Do not post this to the Kaggle Writeup Index until the tagged
> repository regenerates the exact submission CSV.

## Submission card

```nix
code_url: https://github.com/AliShahroor/FinalReport_AppliedDeepLearning/tree/wattbot-2026-verification
writeup_url: https://github.com/AliShahroor/FinalReport_AppliedDeepLearning/blob/wattbot-2026-verification/WATTBOT_WRITEUP_VERIFICATION_DRAFT.md
generation_model: Qwen3.5-27B
embedding_model: Qwen3-Embedding-8B
reranker_model: Qwen3-Reranker-8B
other_models: optional diagnostic specialist/verifier models; disclose only if present in the final answer path
leaderboard_score: 0.966 recorded public score; exact reproduction pending
external_data: pinned WattBot source corpus and competition-provided data only
hardware: QCRI Panther GPU runs; exact device to be recorded from the final run log
cost_estimate: record from the final reproducible run
wall_clock: record from the final reproducible run
```

## Status of the reported result

The team recorded a public WattBot 2026 score of `0.966` for
`submissions/testing_variants/testing38_q157_q306_reverted.csv`. The public
leaderboard used approximately 56 percent of the test data; the remaining
portion was reserved for final evaluation.

The CSV passes the local schema and row-invariant validator. However, the
current repository evidence shows that the final q157 and q306 values were
selected through a source audit and controlled submission variants after the
blind prediction was generated. The current verifier was not the generator of
those two final values. Therefore, this result must not be described as fully
verified until a clean tagged pipeline regenerates the same CSV.

## Approach

The system is an evidence-grounded retrieval-augmented generation pipeline.
It extracts page-aware text, table, and figure information from the pinned
scientific corpus; retrieves candidate evidence with BM25 and dense Qwen
embeddings; fuses the rankings; reranks candidates with a neural reranker;
and supplies a compact evidence set to a structured-answer generator.

The output contract contains an answer value, answer unit, supporting source
IDs and URLs, supporting material, and an explanation. A deterministic
post-processing stage validates the schema, normalizes units and ranges,
checks citations, and preserves abstention when the evidence is insufficient.

The reusable pipeline is:

```text
PDFs and metadata
  -> page-aware extraction
  -> BM25 retrieval
  -> Qwen3-Embedding-8B dense retrieval
  -> reciprocal-rank fusion
  -> Qwen3-Reranker-8B reranking
  -> compact evidence budget
  -> Qwen3.5-27B structured generation
  -> normalization and validation
  -> submission CSV
```

## Knowing when not to answer

Questions that cannot be supported by the corpus should be represented as
abstentions with blank answer and evidence fields. The validation layer checks
that abstentions are clean and that unsupported answers are not accompanied by
invented citations.

## Handling disagreement and sources

Retrieval is intentionally broader than citation selection. Candidate papers
are retrieved to reduce recall errors, but only documents that support the
final answer should be cited. When sources differ in precision or scope, the
pipeline keeps the source context and applies answer normalization and unit
checks. Source-specific arithmetic and table/figure evidence must remain in
the saved run artifacts.

## What must be completed before posting

1. Remove machine-specific paths and make all input paths configurable.
2. Pin the exact source corpus, model identifiers, package versions, and
   generation configuration.
3. Run the complete pipeline from a clean checkout without a blind-answer CSV
   being used as an input.
4. Confirm that the generated CSV has the same IDs, values, units, references,
   and evidence fields as the recorded submission.
5. Save the complete log and checksum of the generated CSV.
6. Commit the code, configuration, writeup, and reproducibility log.
7. Create and push the exact tag referenced by `code_url` and `writeup_url`.
8. Only then post the submission card in the pinned Kaggle discussion.

## What we must not claim

We must not claim that the current public score has been reproduced until the
clean rerun succeeds. We must not present source-audited blind-test edits as a
generic automatic rule, and we must not include hidden labels, private API
keys, or hardcoded blind-test answers in the verification repository.

## What we would do with another week

We would improve page-aware table and figure routing, evaluate additional
source-disjoint folds, add citation-entailment checks, and measure accuracy
against GPU time and energy. These are research extensions and are separate
from the requirement to reproduce the selected submission.
