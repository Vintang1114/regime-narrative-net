# Holdout log

Research holdout looks for the warning models; one look per id, written here before it runs.

## Ideas

| id | date written | rules | holdout look date | result |
|----|--------------|-------|-------------------|--------|
| vol_spike_persist3 | 2026-12-30 | Alert on day t only when the vol_spike_20d rule fired on each of the k=3 consecutive trading days t-2, t-1 and t, all judged against the same fold threshold vol_spike_20d learns in its own walk-forward fit (purged, frozen labels). Score for AUC: the minimum vol_spike_20d score over those 3 days. k=3 is fixed in advance and never varied; no other parameter is fitted. Development run uses data through 2025-12-31 only. | | |
| incremental-dmd-over-vol | 2026-12-30 | Does hankel_dmd_shift add warning value on top of vol_spike_20d? Two logistic regressions (numpy, L2 penalty C=1.0, features standardized on each fold's training rows, intercept not penalized, no tuning): A = vol_spike_20d only, B = vol_spike_20d + hankel_dmd_shift. Fitted inside evaluate's purged expanding walk-forward folds (same aligned days, min_train, step, test_start, horizon purge), so each fold trains only on past rows. Metric: pooled out-of-sample AUC of B minus A, with a paired circular block-bootstrap 95% range (regime_net.uncertainty, 60-day blocks, 2000 resamples, seed 0). DMD adds value only if the range is above 0. Frozen label spec; data through 2025-12-31 (holdout.DEFAULT_END). Run: python -m regime_net.incremental | | |
| episode-speed | 2026-12-30 | EXPLORATORY (4 episodes; no strategy from it). Classify each fixed episode in evaluate.EPISODES by SPY's fall speed. SPY level = exp(cumulative sum of SPY daily log returns); inside the episode (its trading days from first to last day, inclusive), drawdown on each day = level / running maximum of the level since the episode's first trading day - 1. The trough is the first day with the most negative drawdown. "sudden" if the trough is at most 15 trading days after the episode's first trading day (offset 0..15), otherwise "slow". Per class, report each warning model's episode warn rate from evaluate.episode_table (episodes marked "yes" / episodes marked "yes" or "no"; "not in test period" excluded) and the median lead days over warned episodes (trading days from the model's first alert, which for a warned episode lies in the warning span, to the onset). Rule, 15 days and metrics fixed before any output is seen; never varied. Data through 2025-12-31 (holdout.DEFAULT_END). Run: python -m regime_net.episodes | | |
| boosting-warning | 2026-12-30 | Small nonlinear warning model on several features at once. sklearn HistGradientBoostingClassifier with max_depth=2, max_iter=100, learning_rate=0.05, min_samples_leaf=50, random_state=0, early_stopping=False, every other setting left at its default; no tuning ever, no hyperparameter search ever. Features, each computed on day t from prices up to t only: vol_spike_20d, hankel_dmd_shift and dmd_recon_error (evaluate.model_scores); SPY 5-, 20- and 60-day log returns; SPY drawdown from its 252-day high; SPY realized-vol term structure (20-day vol / 60-day vol); TLT minus SPY 20-day log return. Rows are the days evaluate aligns its scores on (rows missing a feature are dropped). Fitted inside evaluate's purged expanding walk-forward folds (same min_train, step, test_start, horizon purge as evaluate.walk_forward) with the frozen labels; training rows with unknown target are skipped. Alert threshold: evaluate.fit_threshold on the fold's training-row probabilities. Metrics: pooled out-of-sample AUC and auc_gain = AUC minus vol_spike_20d AUC on the same days, with paired circular block-bootstrap 95% ranges (regime_net.uncertainty, 60-day blocks, 2000 resamples, seed 0); chance-level event recall and precision from evaluate.chance_recall. Only 6 onsets, so expect noise. Data through 2025-12-31 (holdout.DEFAULT_END). Run: python -m regime_net.boosting | | |
| multi-market | 2026-12-30 | Apply the SAME frozen label spec (labels.FROZEN_SPEC, unchanged, via labels.build_labels) to each target market QQQ, IWM, EEM, TLT, HYG and GLD, using that market's own daily log returns in place of SPY's. Run the existing warning models (evaluate.MODELS: vol_spike_20d, hankel_dmd_shift, dmd_recon_error) with that market as the target: vol_spike_20d is computed on that market's own returns; the DMD scores use the full universe as now (evaluate.model_scores with reference_symbol set to the market). Same purged expanding walk-forward as evaluate.walk_forward (same aligned days, min_train, step, test_start, horizon purge, fit_threshold). Per market: AUC of each model with its paired circular block-bootstrap 95% range; auc_gain = each DMD model's AUC minus that market's vol_spike_20d AUC on the same days, with its paired block range (regime_net.uncertainty, 60-day blocks, 2000 resamples, seed 0); event recall with its Wilson range and onset count; the chance check (evaluate.chance_recall, 2000 circular shifts). Markets and models fixed in advance; nothing fitted beyond evaluate's own fold thresholds. Data through 2025-12-31 (holdout.DEFAULT_END). Run: python -m regime_net.markets | | |
| cross-asset | 2026-12-30 | Do cross-asset stress features add warning value on top of vol_spike_20d? Features, each computed on day t from daily log returns up to t only: credit_gap_20d = HYG minus LQD 20-day log return (sum of the last 20 daily log returns); dollar_20d = UUP 20-day log return; spy_tlt_corr_60d = 60-day rolling Pearson correlation of SPY and TLT daily log returns (all 60 days required). Two logistic regressions (incremental.fit_logistic: numpy, L2 penalty C=1.0, features standardized on each fold's training rows, intercept not penalized, no tuning): A = vol_spike_20d only, B = vol_spike_20d + the three features. Rows are the days evaluate aligns its scores on that have every feature; A and B use the same rows. Fitted inside incremental's purged expanding walk-forward folds (same min_train, step, test_start, horizon purge as evaluate.walk_forward), so each fold trains only on past rows. Metric: pooled out-of-sample AUC of B minus A, with a paired circular block-bootstrap 95% range (regime_net.uncertainty, 60-day blocks, 2000 resamples, seed 0). Cross-asset features add value only if the range is above 0. No alert threshold and no chance check of alerts (incremental has no thresholds). Frozen label spec; data through 2025-12-31 (holdout.DEFAULT_END). Run: python -m regime_net.crossasset | | |
| extended-history | 2026-12-30 | Separate run of the full walk-forward evaluation (evaluate's models, purged expanding folds, min_train, step, horizon purge, frozen label spec, fold thresholds) on daily data from 2005-01-01 through 2025-12-31 (holdout.DEFAULT_END) only; earlier walk_forward runs are untouched and this one is logged as its own kind, `extended`. Universe rule `available`, fixed before any output is seen: each fold's DMD universe (hankel_dmd_shift, dmd_recon_error) is the model-universe symbols with a daily return on every SPY trading day from the first return through that fold's test end, i.e. over the fold's whole (expanding) training window plus its test window; no symbol is added inside a window, missing bars are never filled or forward-filled, and the fold's threshold is fitted on that same universe's scores. vol_spike_20d and vol_spike_persist3 use SPY only. Metric: auc_gain of each DMD model vs vol_spike_20d with the paired block range; number of scored onsets per model and evaluate.chance_recall are reported. Run: python -m regime_net.extended | | |

## Reading rule

Written 2026-12-30, before any holdout look. It applies to every id above and to every id added later.
`regime-evaluate --holdout-look` refuses an id that has no line under "Per idea" below.

- **One metric, one direction.** Each idea's line names the single metric its look is judged on and
  which way counts as success. Everything else the run prints is secondary and cannot turn a miss into
  a success.
- **Success** means the whole 95% range is on the stated side of the stated bound (for a difference,
  above 0). For AUC and AUC differences a holdout look uses `regime_net.uncertainty.holdout_interval`
  (see "Holdout-look range" below: the same paired circular 60-day block resamples, 2000, seed 0,
  studentized); "paired block range" in the lines under "Per idea" means this range. Event recall
  uses the Wilson range. A range on the other side is "wrong direction", not a success, and its sign
  is not flipped. Development-period results (2015-2025, n >= 1772 days) keep the plain percentile
  block range; they are unchanged.
- **Holdout-look range.** Chosen 2026-12-30, before any look (idea 66), on synthetic data only with
  `python -m regime_net.coverage --candidates` (n=250, 1000 trials, seed 42; true AUC difference 0).
  The old range, the plain percentile of the paired 60-day block resamples, missed the true value in
  24.7% of trials at 95% (nominal 5%) and 13.7% at the corrected K=6 level (nominal 0.83%). Miss
  rates of every candidate, at 95% / K=6 (42-43 trials with an undefined range not counted):

  | method | miss at 95% | miss at K=6 |
  |--------|-------------|-------------|
  | percentile, 60-day blocks (old) | 24.7% | 13.7% |
  | percentile, 20-day blocks | 26.8% | 15.5% |
  | percentile, 10-day blocks | 33.3% | 21.1% |
  | stationary bootstrap, mean 20 days | 27.6% | 15.7% |
  | stationary bootstrap, mean 10 days | 31.3% | 19.4% |
  | studentized, 60-day blocks (adopted) | 10.0% | 1.9% |
  | studentized, 40-day blocks | 11.3% | 2.3% |
  | studentized, 30-day blocks | 13.7% | 2.9% |
  | studentized, 20-day blocks | 17.6% | 5.2% |
  | studentized, 10-day blocks | 27.7% | 10.5% |
  | circular-shift test (p-value, shifts 20 to n-20) | 8.9% | 4.7% |

  No method is within 1 point of nominal at both levels, so the most conservative at the level that
  decides (K=6) is adopted: the studentized (bootstrap-t) 60-day block range, 1.9% against 0.83%.
  Even so it still misses about twice as often as nominal, and its 95% range about twice as often as
  5%.
- **Amendment 2026-12-30 (before any look): the declared coverage action applies.** The coverage check
  had declared in advance (`regime_net.coverage`, idea 42): "if one side exceeds 5% at n=250, a
  2026-only range is read as inconclusive". It triggered (one side 12.6%). So a range from fewer than
  500 scored holdout days is read as **inconclusive**, whatever it shows: no success and no wrong
  direction (`evaluate.MIN_HOLDOUT_DAYS_FOR_RANGE`). The studentized range above is still computed and
  reported with its method, for information only. Calling a 2026-only look "weak evidence" instead
  would have swapped the declared consequence after the result was seen; that wording is withdrawn.
  Any future change of method needs ONE method and its pass mark fixed before its coverage run,
  tested on several synthetic persistence settings, and reported even if it fails.
- **Multiple looks.** K is the number of non-exploratory ids in the Ideas table on the day of the
  first holdout look, frozen then. Every id's success needs its AUC-difference range at level
  1-0.05/K to be above 0; "the range" in the lines under "Per idea" means this corrected range. The
  95% range is printed too, and cannot on its own make a success. Ids added after the first look
  (date written later than that day) can only be descriptive.
- **Inconclusive:** a range that includes the bound. Any claim about events (event recall, warned
  onsets) is also inconclusive when fewer than 5 label onsets are scored in the look, whatever the
  range shows: a 1/1 or 2/2 is not a win. The floor of 5 is fixed here.
- **Always report** the number of scored onsets, the metric and its range, and the verdict, whichever
  way it goes. The result cell above gets the verdict and the look date.
- **No re-looks.** One look per id. No second look, new variant or new id built to retry an idea after
  its look, inconclusive ones included.
- **Out of sample, not blind.** The dashboard's live status cards and notifications have shown 2026
  prices and alerts since 2026, so a look is out of sample for every model but not unseen by people.
- This rule covers only the warning-model looks in this file. The news test keeps its own rule in
  [TEST_PLAN.md](TEST_PLAN.md) (97.5% range, two looks) and the frozen label spec is unchanged.

### Per idea

- `vol_spike_persist3`: metric `auc_gain` of vol_spike_persist3 (its AUC minus vol_spike_20d's AUC on
  the same holdout days, paired block range); success if the range is above 0. Event recall is
  secondary, reported with onset count and Wilson range, and inconclusive under 5 onsets.
- `incremental-dmd-over-vol`: metric pooled out-of-sample AUC of B minus A as written in its rules;
  success if the paired block range is above 0.
- `episode-speed`: exploratory, no success verdict. All four episodes precede 2026, so a holdout look
  adds no episode; if one is run it is reported as descriptive only and every event claim is
  inconclusive (4 episodes, under the floor of 5).
- `boosting-warning`: metric `auc_gain` of the boosting model (its AUC minus vol_spike_20d's AUC on the
  same holdout days, paired block range); success if the range is above 0. Event recall is secondary and
  inconclusive under 5 onsets.
- `multi-market`: metric per-market `auc_gain` of each DMD model (hankel_dmd_shift and dmd_recon_error; its AUC
  minus that market's vol_spike_20d AUC on the same holdout days, paired block range), read market by market; success
  for a market and model if the range is above 0. Event recall and the chance check are secondary, and any event claim
  for a market is inconclusive when fewer than 5 label onsets are scored for it.
- `cross-asset`: metric pooled out-of-sample AUC of B minus A as written in its rules; success if
  the paired block range is above 0.
- `extended-history`: metric `auc_gain` of each DMD model (hankel_dmd_shift, dmd_recon_error) vs
  vol_spike_20d over 2005-2025 (paired block range, same days); success for a model if its range is
  above 0. Event claims (event recall, chance check) are inconclusive under 5 scored onsets.

## Post-hoc tests

Development-period tests (data through 2025-12-31 only) written after a result they follow up was
seen, so they are labelled post-hoc. Each is declared here before its first run, with one method and
one reading rule, and no other variant of it will be run. They are not in the Ideas table: they never
get a holdout look and do not count toward K.

| id | date written | rules | run date | result |
|----|--------------|-------|----------|--------|
| rank-addon | 2026-12-30 | POST-HOC (follow-up to incremental's same-row check, which showed the per-fold logistic fit alone lowers vol_spike_20d from AUC 0.791 to 0.698 on the same days). Fit-free rank average; nothing is fitted or tuned. Scores: vol_spike_20d and hankel_dmd_shift from evaluate.model_scores (default WalkForwardConfig) on the days it aligns, and the cross-asset features as crossasset.cross_asset_features defines them (credit_gap_20d, dollar_20d, spy_tlt_corr_60d) put on those same days. Each score is oriented so that higher means more warning: vol_spike_20d and hankel_dmd_shift as evaluate.model_scores defines them; credit_gap_20d negated (HYG lagging LQD = credit stress); dollar_20d as is (dollar rally = risk-off); spy_tlt_corr_60d is NOT used (amended 2026-12-30 before any run: its stress direction is ambiguous, rising in inflation selloffs and falling in flights to quality, so no sign can be declared without looking). Causal percentile of a score on day t: the mid-rank of its value on t among that score's own values on the trailing 252 aligned days up to and including t (1 = lowest, ties get the average rank), divided by 252; undefined unless all 252 values exist. A = the vol_spike_20d percentile. B = the mean of the vol_spike_20d percentile and the add-on percentile. Two add-ons, each its own comparison: (1) hankel_dmd_shift; (2) cross-asset, whose add-on percentile is the mean of the credit_gap_20d and dollar_20d percentiles. Rows: exactly the out-of-sample rows incremental.run_incremental scores (its purged expanding walk-forward folds on the aligned days, min_train, step, test_start, horizon purge, and the calm-day filter: only days with a known frozen-label target); for the cross-asset comparison, those rows where both feature percentiles exist (the number dropped is reported), with A scored on the same rows. Metric: pooled AUC of B minus A, with the paired circular 60-day block-bootstrap 95% range (regime_net.uncertainty.interval, 2000 resamples, seed 0, via incremental.compare). Sanity gate, checked first on each comparison's rows: the AUC of A must be within 0.01 of the AUC of the raw vol_spike_20d score on the same rows (the 252-day percentile is monotone only within its window, so it can drift); if not, that comparison reports "gate failed" and gives no B verdict. Reading rule, per comparison that passes the gate: success if the whole 95% range of B minus A is above 0; worse if it is wholly below 0; otherwise inconclusive. No other variant (window, orientation, weights, features, rows) will be run. Frozen label spec; data from 2015-01-01 through 2025-12-31 (holdout.DEFAULT_END). Run: python -m regime_net.rankaddon (logged as run kind rank-addon, label post-hoc) | | |

## Data start

Written 2026-12-30, before any holdout look. The first day of data each id uses, fixed by the window
its development run used (2015-01-01, the window before the 2005 download; extended-history was
declared from 2005-01-01), not by comparing results. A look loads from this day whatever
`DATA_START_DATE` says or the database holds, and is refused if the line is missing or SPY prices
start more than 4 days after it (market holidays). Every new id needs a line before its look.

- `vol_spike_persist3`: 2015-01-01
- `incremental-dmd-over-vol`: 2015-01-01
- `episode-speed`: 2015-01-01
- `boosting-warning`: 2015-01-01
- `multi-market`: 2015-01-01
- `cross-asset`: 2015-01-01
- `extended-history`: 2005-01-01
- `rank-addon`: 2015-01-01
