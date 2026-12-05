# Data notes (measured on the real corpus)

Source: `ebm_nlp_2_00` from https://github.com/bepnye/EBM-NLP, `starting_spans`, aggregated labels. Numbers below come from `scripts/prepare_data.py` run on that release.

## Split sizes
| Split | Abstracts | Source |
|---|---|---|
| train | 4,331 | crowd labels, 90% of the training partition (by PMID hash) |
| dev | 463 | crowd labels, 10% of the training partition |
| test | 191 | expert labels (`test/gold`), official test set, no PMID overlap with train |

The training partition has 4,794 unique PMIDs in the files I inspected, which differs slightly from counts quoted in some papers (for example 4,741). Report the counts from your own run.

## Properties that affect the project
- **Alignment:** all 1,354,860 tokens aligned to character offsets in the raw text; 0 spans dropped, 0 failed the verbatim check. (Spans are built from character offsets, so they are verbatim by construction.)
- **Empty elements are rare.** Missing annotation files mean "no spans" (there are no annotated-but-empty files). Empty rates: population 0.05% (train) / 1.0% (test), intervention 0.3% / 1.6%, outcome 2.5% / 0.5%. So the empty-vs-empty reward case is a minor edge case.
- **Many spans per abstract:** about 3.5 population, 6.9 intervention and 6.8 outcome spans per dev abstract. Targets are long JSON lists.
- **Duplicate gold spans are common.** Removing duplicates on the normalized form deleted 1,017 of roughly 4,150 test spans (about 25%). Scoring therefore uses set semantics, and numbers are not comparable with position-aware metrics. A perfect deduplicated output scores 1.0 (regression test).
- **Long spans:** some starting_spans are whole clauses or sentences, so partial matching matters.
- **Chunking:** with `--chunk-max-chars 600`, 634 spans (about 0.7%) crossing a chunk boundary are dropped from chunked files.

## Sanity checks run
- Gold-as-prediction on test: strict and partial micro-F1 = 1.0000.
- Gold target reward on dev: 1.0 for every abstract.
- Empty JSON: mean reward 0.007. Whole abstract in every field: mean 0.017. Population only: mean 0.216 (hard recall cap).
