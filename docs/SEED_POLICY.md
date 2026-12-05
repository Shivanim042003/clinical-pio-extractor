# Seed policy

- Dev split: first 10% of training abstracts by SHA-1 of the PMID. No seed, fully deterministic.
- Test split: the official EBM-NLP expert-labeled set. Never used for tuning.
- Ablation grid (rank, data size): one seed, 42.
- Chosen config: three seeds, 42, 43, 44.
- Bootstrap: n_boot=2000, seed=0, resampling abstracts.
- Every run records: seed, config file, library versions, GPU type, date, and the data stats file.
- Reward thresholds are tuned on dev only and frozen before any test-set run.
