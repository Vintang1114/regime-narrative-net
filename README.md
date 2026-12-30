# regime-narrative-net

[![Tests](https://github.com/Vintang1114/regime-narrative-net/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Vintang1114/regime-narrative-net/actions/workflows/tests.yml) [![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/Vintang1114/regime-narrative-net/main/pyproject.toml)](https://www.python.org/downloads/) [![License](https://img.shields.io/github/license/Vintang1114/regime-narrative-net)](https://github.com/Vintang1114/regime-narrative-net/blob/main/LICENSE)

**Market Regime & Narrative Network.** An open-source, reproducible Python platform. It watches
10–20 correlated assets and detects sudden **market regime shifts** with rolling-window
**Dynamic Mode Decomposition (DMD)** and **correlation graphs**. It then tests whether
**LLM-extracted narrative sentiment** improves on the pure-math baseline.

## Research question

> Does adding LLM narrative sentiment (Phi-4 run locally, with an optional devil's advocate)
> detect regime shifts better than DMD + correlation-graph features alone, **out of sample,
> on data the LLM could not have seen in training**?

## Architecture

```
 prices (yfinance/CSV) ──► ingest.py ──► DuckDB ◄── ingest.py ◄── news (JSON / feeds)
                                          │  prices · news_events · sentiment_signals
                                          │  llm_cache · runs
             ┌────────────────────────────┼──────────────────────────────┐
             ▼                            ▼                              ▼
     dmd.py  (pure math)          llm_scout.py  (narrative)        app.py (Streamlit)
     rolling DMD spectra          Phi-4 scorer, cached by
     correlation-graph stats      sha256(model, prompt_version, article_id)
             └──────────── walk-forward evaluation (baseline vs. baseline+narrative) ──► runs
```

| Module | Purpose | Status |
|---|---|---|
| `config.py` | Settings read only from `os.environ` (and an optional `.env`) | Week 1 ✅ |
| `db.py` | DuckDB schema, point-in-time queries, LLM cache, run registry | Week 1 ✅ |
| `ingest.py` | Load prices (CSV/yfinance) and news (JSON) | Week 1 ✅ |
| `gdelt.py` | Download and filter GDELT headlines, four fixed batches a day | Week 3 ✅ |
| `labels.py` | Frozen ground-truth stress labels and regime-shift onsets | Week 2 ✅ |
| `dmd.py` | Hankel DMD, auto rank (Gavish–Donoho), graph features, daily shift score | Week 2 ✅ |
| `narrative.py` | Daily news signal and the planned test | Week 3 ✅ |
| `volatility.py` | Second target: SPY volatility over the next 20 days, with a HAR baseline | Week 3 ✅ |
| `uncertainty.py` | 95% ranges from block resampling | Week 3 ✅ |
| `test_plan.py` | Frozen settings of the [test plan](docs/TEST_PLAN.md) | Week 3 ✅ |
| `evaluate.py` | Purged expanding-window walk-forward, metrics, run logging | Week 2 ✅ |
| `llm_scout.py` | Prompting, cache-first scoring, signal timestamps | Phi-4 and Gemini work; Claude stubbed |
| `app.py` | Dashboard: today's status, scores vs. alert thresholds, model comparison | Works; narrative overlay in Week 4 |

## Leak-free methodology

1. **Two clocks on every article.** `news_events.published_at` is when the source says it came
   out. `ingested_at` is when *we* first saw it, and it is first-write-wins. A point-in-time
   query (`db.news_as_of`) needs **both** to be at or before the decision time, minus an embargo.
   For the GDELT archive, `ingested_at` is the batch time, or the file's Last-Modified time if later.
   `news_batches` records when each file was really downloaded and which headline filter was used.
2. **Signals carry `available_at`.** This is `max(published_at, ingested_at) + embargo`. Models
   join on `available_at` only. A signal at `t` can only affect the bar after `t`.
3. **Post-cutoff evaluation.** The walk-forward test window (`EVAL_START_DATE`) must start after
   the LLM's training-data cutoff. Otherwise the model may simply "remember" what happened.
4. **Causal features.** A DMD or graph feature at `t` uses only returns at or before `t`.
5. **Reproducible LLM calls.** Responses are cached under `sha256(model, prompt_version, article_id)`.
   The test plan pins Phi-4 to one exact file. `GEMINI_MODEL` must be an exact model id; blank values and `latest` aliases are rejected.
   Bumping `PROMPT_VERSION` invalidates the cache on purpose. Each experiment is logged in `runs`
   with its git SHA and config.
6. **No secrets in git.** Keys live only in a git-ignored `.env` and are read via `os.environ`.
   The tests run with no keys and no network, and they guard both.

## Ground truth and evaluation

**Labels (`labels.py`, frozen as `stress-v1`).** A day counts as *stress* when SPY's drawdown from
its trailing 252-day high is at most **−10%** (the standard "correction" definition) **or** its 21-day
realized volatility is at least **30%** annualized (the realized analogue of the VIX-30 stress level).
These are published conventions and were not fitted to any data. An *onset* is the first stress day
after 21 calm days. The prediction target asks: *does an onset happen within the next 20 trading days?*
It is defined on calm days only. A test pins the spec's fingerprint, so any change to a threshold
has to be made on purpose.

**Models compared**, each a single causal daily score:

| Model | Score |
|---|---|
| `vol_spike_20d` | Trivial baseline: robust z-score of 20-day realized vol vs. the past year |
| `hankel_dmd_shift` | Mean robust z-score of Hankel-DMD spectral-radius jumps, unstable-mode count, correlation-graph density and correlation eigenvalue gap |
| `dmd_recon_error` | Robust z-score of the Hankel-DMD one-step reconstruction error vs. the past year |

**Walk-forward.** All models are scored on identical days. Expanding training window, then the next quarter (63 days) predicted out of sample.
Each fold learns only an alert threshold (best F1 on its training data). Training rows from the last
20 days before each fold are **purged**, because their targets look into the test period. Reported
metrics: AUC, daily precision/recall/F1, event recall and mean lead time. Each model's run is
logged in `runs` with its config, label fingerprint and git SHA.

**Second target (`volatility.py`).** Regime shifts are rare, so SPY's volatility over the next 20
trading days is tested too. The baseline is a HAR-type regression on 5-, 20- and 60-day volatility, and
a signal has to explain what that baseline misses. Metrics carry 95% ranges from resampling 60-day blocks.

**Test plan.** How the news signal will be judged was written down before any headline was scored:
[docs/TEST_PLAN.md](docs/TEST_PLAN.md).

## Setup (one command)

```bash
make install      # creates .venv, installs the package, copies .env.example → .env
```

Then:

```bash
make test         # offline test suite: no keys, no network, in-memory DuckDB (also run by CI on every pull request)
make data         # download daily prices for the default 16-ETF universe
make check-data   # re-check the prices (also run by make data); exits 1 on errors, warnings are printed only
make news         # download GDELT market headlines since January 2025 (about 18 GB of traffic)
ollama pull phi4:14b   # once: the local model that scores headlines (9 GB; needs ollama.com)
make score        # score 20 waiting headlines on this computer, free (LIMIT=1000 for more)
make news-test    # progress of the news test; LOOK=1 runs the first planned look when it is ready
make baseline     # Hankel-DMD + correlation-graph features and shift score
make evaluate     # walk-forward: vol-spike baseline vs. DMD scores, logged to `runs`
make app          # Streamlit dashboard
```

**Open with one click (Mac).** `make launcher` puts a `Regime Dashboard.command` file on your Desktop.
Double-click it to start the dashboard and open it in your browser; close its Terminal window to stop it.
Use `make launcher DEST="$HOME/Applications/Regime Dashboard.command"` to put it somewhere else.

**Mac app:** `make mac-app`, then open Regime Dashboard from Applications (pin it to the Dock).
It builds `~/Applications/Regime Dashboard.app`: the dashboard in its own window with a Dock icon and
no Terminal. Closing the window or pressing ⌘Q stops the dashboard. Logs go to
`~/Library/Logs/RegimeDashboard.log`. To pin it, drag the app from Applications into the Dock. Moved the repo? Run `make mac-app` again.

**Daily refresh (Mac, opt-in):** `make daily-refresh-install` adds a LaunchAgent
(`~/Library/LaunchAgents/com.regime-narrative-net.daily-refresh.plist`) that runs
`regime-ingest prices --yfinance` from `.venv` at 18:30 local time, Monday to Friday, in the repo folder.
The ingest reads `.env` itself, so `REGIME_NOTIFY` and `REGIME_POST_INGEST` work as usual; the plist holds
paths only, no keys. Output goes to `~/Library/Logs/regime-narrative-net/daily-refresh.log`.
`make mac-app` never installs it; `make daily-refresh-uninstall` removes it. A Mac that is asleep at
18:30 runs it when it wakes. Moved the repo? Run the install again.

LLM keys (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`) are optional: `make score-gemini` uses Gemini
for comparison, and Phi-4 needs no key. Put them in `.env`, along with a pinned `GEMINI_MODEL`; that file is git-ignored.

## Roadmap

- **Week 1:** repo hygiene, schema, ingestion, offline tests ✅
- **Week 2:** frozen regime labels, Hankel DMD + auto rank, shift score, walk-forward harness ✅
- **Week 3:** ← *next*: Phi-4 scoring + devil's advocate, news ingestion from feeds
- **Week 4:** walk-forward evaluation harness, dashboard, write-up

## News data

Headlines come from [The GDELT Project](https://www.gdeltproject.org/), which allows any use and
redistribution with credit and a link. GDELT provides headlines only, not article text.

## License

[MIT](LICENSE)
