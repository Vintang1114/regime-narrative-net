# Holdout log

Research holdout looks for the warning models; one look per id, written here before it runs.

## Ideas

| id | date written | rules | holdout look date | result |
|----|--------------|-------|-------------------|--------|
| vol_spike_persist3 | 2026-12-30 | Alert on day t only when the vol_spike_20d rule fired on each of the k=3 consecutive trading days t-2, t-1 and t, all judged against the same fold threshold vol_spike_20d learns in its own walk-forward fit (purged, frozen labels). Score for AUC: the minimum vol_spike_20d score over those 3 days. k=3 is fixed in advance and never varied; no other parameter is fitted. Development run uses data through 2025-12-31 only. | | |
| incremental-dmd-over-vol | 2026-12-30 | Does hankel_dmd_shift add warning value on top of vol_spike_20d? Two logistic regressions (numpy, L2 penalty C=1.0, features standardized on each fold's training rows, intercept not penalized, no tuning): A = vol_spike_20d only, B = vol_spike_20d + hankel_dmd_shift. Fitted inside evaluate's purged expanding walk-forward folds (same aligned days, min_train, step, test_start, horizon purge), so each fold trains only on past rows. Metric: pooled out-of-sample AUC of B minus A, with a paired circular block-bootstrap 95% range (regime_net.uncertainty, 60-day blocks, 2000 resamples, seed 0). DMD adds value only if the range is above 0. Frozen label spec; data through 2025-12-31 (holdout.DEFAULT_END). Run: python -m regime_net.incremental | | |
