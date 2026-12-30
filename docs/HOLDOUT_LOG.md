# Holdout log

Research holdout looks for the warning models; one look per id, written here before it runs.

## Ideas

| id | date written | rules | holdout look date | result |
|----|--------------|-------|-------------------|--------|
| vol_spike_persist3 | 2026-12-30 | Alert on day t only when the vol_spike_20d rule fired on each of the k=3 consecutive trading days t-2, t-1 and t, all judged against the same fold threshold vol_spike_20d learns in its own walk-forward fit (purged, frozen labels). Score for AUC: the minimum vol_spike_20d score over those 3 days. k=3 is fixed in advance and never varied; no other parameter is fitted. Development run uses data through 2025-12-31 only. | | |
