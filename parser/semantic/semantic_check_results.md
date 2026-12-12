# Semantic check: measured results

Measured on 86 documents and 289 hand-labeled assertions, 136 of them wrong
(47%). Flagging at random would be right 47% of the time.

| Method | Flagged | Precision | Recall | Time per document (CPU) |
| --- | --- | --- | --- | --- |
| `text` | 11 | 73% | 6% | under 1 ms |
| `embedding` | 6 | 50% | 2% | 38 ms |
| `nli` | 28 | 64% | 13% | 213 ms |

Precision is the share of flagged assertions that are really wrong. Recall is
the share of all wrong assertions that the method flags. Times vary between
runs.

`embedding` did not beat random at any threshold from 0.4 to 0.9. All three
methods miss most errors, mainly wrong arguments and wrong predicates.

Default: `off`, so the export is unchanged unless the check is turned on.

Recommended when the check is on: `nli`. It finds the most errors (13%), its
flags are right 64% of the time against 47% at random, and it costs about
0.1 to 0.2 s per document on CPU. `text` is a free addition that is right 73%
of the time but finds only 6%. `embedding` was no better than random at any
threshold and is not recommended.

No method is strong: each misses at least 87% of the wrong assertions, mainly
wrong arguments and wrong predicates.

## Rules that were removed

The issue asked for two more text rules. Both were built, measured and removed
because they were close to random:

- Argument entity mentioned in the evidence: flagged 93 assertions, 45% really
  wrong (47% at random).
- Numbers and dates in the evidence: flagged 4 assertions, 25% really wrong.

Because fuzzy matching was only needed for these rules, `rapidfuzz` is not used.

## Errors no method catches well

Best recall of any method, by label code:

- T01 (entity type): 0%
- A03 (arguments), 77 cases: 10%
- P01 (predicate), 45 cases: 4%
- S02 (modality): 5%
- S03 (factuality or scope), 44 cases: 7%

These need real understanding of the sentence. NLI was the best at argument
errors but still missed about 90% of them.

## Not yet covered

- Results on the hand-checked subset: the tool supports it
  (`--hand-checked`), but the list of hand-checked labels is not available yet.
- `missing_information` (whole-document findings) is not implemented.