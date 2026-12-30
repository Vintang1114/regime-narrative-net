# Test plan: does news add anything to volatility?

**Plan:** `narrative-v4`. **Written:** 29 December 2026. Versions 1 and 2 came before any headline was
scored by a language model. Versions 3 and 4 came after trials on 20 headlines, before the rest were scored.
Each version takes effect with the commit that adds it; see [Changes](#changes). The settings are pinned in
[`test_plan.py`](../src/regime_net/test_plan.py), and a test fails if any of them changes.

## Question

When news is unusually negative, is SPY more volatile over the next 20 trading days than a good
volatility model already expected?

## What was known when this was written

- Prices through 21 December 2026 had been downloaded, and the price-only models had been evaluated
  on them, including the whole test period. This is therefore a look back at known prices, not a live
  forecast. No news signal had been compared with those prices.
- About 90 sampled headlines from four days (8–9 April and 19–20 November 2026) were read to tune the
  headline filter. The filter was then frozen. Headlines were not compared with later prices.
- The same 20 headlines (1 April 2026) had been scored by Gemini with the version 2 prompt and by Phi-4
  with the current one. Those scores were read next to the headlines, not compared with later prices.
- The main test was chosen by simulation with artificial signals, not by looking at news results.

## Main test

| Item | Choice |
|---|---|
| Test period | Trading days from 1 January 2025. Phi-4 was trained in October and November 2024 on data up to June 2024 |
| News | GDELT headlines, four fixed batches a day, filter `gdelt-headlines-v1` |
| Scoring | Phi-4 14B (`phi4:14b`, file `ac896e5b8b34`) run locally with Ollama, prompt `sentiment-v0.2.0`, one score per headline |
| Model settings | Temperature 0, seed 0, replies restricted to the score format, at most 300 output tokens |
| Outcome | Log of SPY's mean squared daily return over the next 20 trading days |
| Baseline | `vol_har`: walk-forward regression on 5-, 20- and 60-day volatility |
| Measure | Correlation between the news signal and the baseline's error (actual minus forecast) |
| Range | Block resampling with 60-day blocks, 2,000 resamples, 97.5% range |

**News signal.** For trading day *t*, take headlines that became available after 21:00 UTC on the
previous trading day and up to 21:00 UTC on day *t*, counting a 15-minute delay. Average
`regime_relevance × (−sentiment)` over them. The signal is the average of the last five trading days'
values, skipping days with no headlines. Higher means more negative, more market-relevant news.

## When we look, and what counts as a win

There are two looks: when **250** and then **500** test days have a known outcome. The first
uses the first 250 test days, roughly calendar 2025, and can happen once every headline up to then is
scored. The second is due around early February 2027. Nothing in this plan changes between the two.

- **News helps:** the whole 97.5% range is above zero at either look.
- **News points the wrong way:** the whole range is below zero. This is not a win. The sign is not flipped.
- **Inconclusive:** the range includes zero at the second look. This does not show that news is useless.

The result is published whichever way it goes.

## How likely is this test to find a real effect?

Simulated with planted signals added to the baseline's real historical errors, using a 95% range. The
stricter 97.5% range used here will detect somewhat less.

| True correlation | 250 days | 500 days |
|---|---|---|
| 0 (no effect) | 8% | 5% |
| 0.14 | 20% | 26% |
| 0.22 | 30% | 42% |
| 0.32 | 52% | 68% |
| 0.45 | 73% | 90% |

The first row is the false-alarm rate. It should be 2.5%, so the ranges are somewhat too narrow and a
narrow win should be read with caution. Weak effects will probably be missed.

## Secondary results

These are reported next to the main test and cannot turn a miss into a win:

- how much the loss (QLIKE) falls when the news signal is added to the baseline with one learned weight;
- regime-shift warnings (`stress-v1`), as a case study. Only two onsets, 13 March 2025 and
  20 November 2026, fall in the test period so far.

Any other signal, prompt, model, horizon or time split is exploratory and will be labeled that way.

## If something goes wrong

- **The model file changes:** its digest is checked for every reply, and scoring stops if it differs.
  Reinstall the original file, or write a new plan version.
- **Missing news batches:** use the headlines that exist. Never fill gaps from another source.
- **A bug in the code:** fix it, rerun everything, and report the results before and after the fix.
- **A headline gets no valid score:** leave it out and report how many. Phi-4 gives the same answer to the
  same request, so trying again would not help.

## Known limits

- Phi-4 is a smaller model and misjudges some headlines. In the trial it rated a war straining oil
  supplies as mildly good for stocks. It may also react to familiar names rather than the news.
- A different version of Ollama or a different computer could give slightly different scores. The trial
  used Ollama 0.40.23 on an Apple M2 Pro.
- GDELT gives headlines only, from a changing mix of sites, sampled four times a day.
- Headlines before 30 December 2026 were downloaded later from GDELT's archive. Its file times show
  each batch existed when claimed, but we did not collect them live.
- Neighboring days overlap: 500 days hold only about 25 separate 20-day windows.

## Changes

- **Clarifications, 29 December 2026, while headlines were being scored and before any result.** Writing
  the code ([`narrative.py`](../src/regime_net/narrative.py)) raised three details this plan left open. No
  setting changed. A test day is a trading day with a news signal, a baseline forecast and a known outcome.
  In the first four test days, the five-day average uses the days there are. A look runs only when every
  headline up to its last day has been scored or left out, and its first result is the one that counts.
- **`narrative-v4`, 29 December 2026, after a second trial on the same 20 headlines.** Gemini's free tier
  allows 20 requests a day, too few for this test, so scoring moves to Phi-4 on a local computer. Phi-4
  was finished before 2025, which lets the test start in January 2025 instead of April 2026: 474 test
  days already had an outcome, against 163. The question, prompt, news filter, signal, measure, number of
  looks and definition of a win are unchanged. Of the 20 trial scores, 19 looked sensible.
- **`narrative-v3`, 29 December 2026, after a trial of 20 headlines.** The old prompt asked for "bearish to
  bullish" without saying for what, so some scores described oil or the dollar instead of stocks. For
  example, two headlines about the US leaving Iran scored −0.80 (oil falls) and +0.70 (stocks rise). The
  new prompt, `sentiment-v0.2.0`, asks what the news means for US stocks overall. The reason was the
  wording of the scores, not market outcomes. All headlines, including those 20, are scored with the new
  prompt. The 20 old scores are kept under the old prompt version and are not used.
- **`narrative-v2`, 29 December 2026, before any scoring.** Version 1 did not say how much Gemini should
  think before answering, what reply format to enforce, or how long a reply may be. These can affect the
  scores, so they are now fixed. `low` was chosen because rating one headline is a short task and
  thinking is billed. Nothing else changed.
- **`narrative-v1`, 29 December 2026.** First version, commit `f00334d`.
