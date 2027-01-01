# Store Sales: the plan

Kaggle's "Store Sales – Time Series Forecasting": daily sales of Corporación Favorita (Ecuador). The task is to forecast **16 days** (2017-08-16 to 08-31) for **1,782 series** (54 stores × 33 product families). It is scored by **RMSLE**, the RMSE on log(1 + sales).

- **Data:** `kaggle/` (not in git). `train.csv`: one row per series per day, 2013-01-01 to 2017-08-15, with `sales` and `onpromotion`. `test.csv`: 28,512 rows (1,782 × 16), with `onpromotion` but no `sales`. Extra files: `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`. Submission: `id,sales`.
- **Why this problem** (roadmap phase 3): it teaches validation over time, features that use only what is known at prediction time, forecasting several days ahead, and many series at once.
- **Who writes what:** **the user** writes the folds, the CV loop, the baselines, the features, the models and the keep rule. **Claude** writes the data analysis, plots and helpers, and reviews.
- **Layout:** `data_analysis.py` (Claude's), notebooks or scripts for the user's steps, `feature_notes.md` (each decision and why).
- **Commits:** one per step, with its notes; new concepts go into `concepts.md`.

## Summary

| Step | What | Prediction | Result |
|---|---|---|---|
| 1 | Look at the data | – | decisions 2–7 |
| 2 | Folds over time | – | 8 windows, checks pass |
| 3 | Trivial model (all zeros) | worked out by hand | 4.414 ± 0.029, matches by hand |
| 4 | Baselines | same week day < moving avg < last value | 4-week weekday 0.506, 7-day MA 0.509, same day 0.576, last value 0.637 |
| 5 | Keep rule | – | gain ≥ 0.01 and ≥ 0.5 SE, wins ≥ 6 of 8 |
| 6 | LightGBM on lag features | none written before the first run; seed noise: the mean moves as much as one fold (~0.005) | global model **0.458** vs 0.506, 8/8 folds, kept; seed noise of the 8-fold mean: std 0.0003 |
| 7 | Classical methods (ETS, ARIMA) | LightGBM wins overall, ahead on the promotion-driven series | Holt-Winters on 3 series: better on GROCERY I (0.130 vs 0.166) and LIQUOR (0.724 vs 0.784), about the same on LAWN AND GARDEN; reason: recency (LightGBM's lags ≥ 16 days). SARIMA (1,0,0)(0,1,1)₇ on GROCERY I: 0.129, about the same as Holt-Winters, as predicted |
| 8 | Kaggle submission | – | not possible: the competition is invitation-only; the problem closes on CV (decision 19) |

## Step 0: setup ✅

Branch `store-sales`, venv in `store-sales/venv` (pandas, LightGBM, statsmodels, scikit-learn), data in `kaggle/`.

## Step 1: look at the data (Claude, `data_analysis.py`)

1. **Dates:** first and last day, and missing days (any day absent for every series). **Result:** 1,684 days, each with all 1,782 rows (3,000,888 in all); only the four Christmas days 2013–2016 are absent. They are added as NaN (decision 2).
2. **Series:** how many are all zeros or start late (zeros until a store opens or a family begins). **Result:** 31.3% of rows are 0. 53 series never sell, 805 start more than 30 days in (333 on 2014-01-02), and 57 have no sale in the last 30 days. Rows before the first sale are dropped from training (decision 3).
3. **Sales:** scale per family, share of zero days, weekly and yearly patterns. **Result:** over the last year, the family means range from 4,620 (GROCERY I) to 0.25 (BABY CARE) a series-day, 18,700× apart. The target is log1p(sales) (decision 4). Weekly pattern: Sunday is 1.29× the average day and Thursday 0.79×.
4. **Extra files:** what each adds, how it joins, and which of its values are known for the test days. (A value not known then can't be a feature.) **Result:** transactions end on 2017-08-15, so same-day values are out (decision 5). Oil runs to 08-31 and is used (decision 6). Holidays run to 2017-12 and are joined by date and location (decision 7); the test window has one, a local holiday in Ambato on 08-24. `onpromotion` is in test.csv.

**Check:** the user reads each finding before step 2.

## Step 2: folds over time (user)

1. **Windows:** 16 consecutive days for all 1,782 series. The first ends on 2017-08-15, and the others step back from it. Each fold trains only on the days before its window (expanding). Decide how many windows and how far apart, and write the reason in `feature_notes.md`. **Chosen:** 8 back to back, 2017-04-10 to 08-15 (decision 1).
2. **Saved:** the window dates go in one place, read by every model, so all of them are scored on the same folds.
3. **Scoring:** RMSLE per fold, plus the mean and spread.

**Check:** no training day is on or after its window's first day; every window has 1,782 × 16 rows. **Result:** all asserts pass for the 8 folds. Fold 0's training data is 2013-01-01 to 2017-04-09 (2,772,792 rows) and its window 04-10 to 04-25 (28,512). `folds.csv`, `store_sales.py`.

## Step 3: trivial model (user)

Predict 0 for every row. Its RMSLE can be worked out by hand from the validation sales, so the CV must print the same number.

**Result:** RMSLE₀ = √(mean of log1p(actual)²). The CV (`02_baselines.ipynb`: `rmsle`, `run_cv`) and the direct hand-check agree on all 8 folds to 4 decimals: 4.3607, 4.4437, 4.4277, 4.4419, 4.3783, 4.4202, 4.4193, 4.4195. Mean 4.414, sd 0.029. The model gets the validation rows without `sales`, as test.csv gives them.

## Step 4: baselines (user)

Last value, the same day last week, and a moving average. Record the fold scores and the spread, which is the noise the keep rule has to beat.

**Prediction (user):** same day last week is best, because sales on a given weekday vary little and other weekdays don't enter it. Last value is worst, because one day stands in for all seven weekdays. The moving average falls between them.

**Result (first three):** last value 0.6366 ± 0.0614, same day last week 0.5755 ± 0.0684, 7-day moving average **0.5087** ± 0.0584. Last value is worst, as predicted. Its two worst folds (0: 0.776, 7: 0.659) are the two whose last training day is a Sunday, the biggest day, so every window day was over-forecast. Moving average beats same day last week, against the prediction: one day carries its own one-off noise, and here that costs more than losing the weekly pattern (variance beats bias).

**Fourth baseline: same weekday, averaged over the last 4 weeks.** It keeps the weekly pattern and averages away the noise. k = 4 rather than 2, for less noise, at the cost of reacting more slowly to trends. **Prediction (user):** better than the 7-day moving average, because it removes the noise as the moving average does but keeps the weekly pattern, which the moving average loses by averaging all weekdays together.

**Result:** same weekday over 4 weeks scores **0.5058** ± 0.0676, against 0.5087 for the moving average, and wins 4 of 8 folds (0, 4, 5, 6). The prediction holds on the mean, but only just. Its big loss is fold 1 (0.570 vs 0.490), caused by the 32 series of store 52, which opens on 2017-04-20. Fold 1's 4 weeks reach back to 03-29, so about 3 of those weeks are pre-opening zeros, and the forecast for those series is far too low (RMSLE 2.43 on them, against 0.51 for the moving average). Without them, the 4-week average also wins fold 1 (0.472 vs 0.489). In fold 0 the window itself contains the opening, so every baseline predicts 0 for those series (RMSLE 3.16 on them), which raises fold 0 for all models. This is decision 3 again: zeros before a series' first sale aren't demand, for baselines as well as for training rows. Fixing it is a change for the keep rule (step 5).

## Step 5: keep rule (user)

Written before any change is tried: minimum mean gain, share of folds won, and how ties count.

**The rule (user, decision 9; `keep_rule` in `store_sales.py`):** a change is kept only if all of these hold, on the same 8 folds against the current model:
1. **Mean gain ≥ 0.01 RMSLE.** RMSLE is on the log scale, so 0.01 is forecasts about 1% closer on a typical row. That's the smallest improvement worth an extra feature, more code or a slower model.
2. **Mean gain ≥ 0.5 × the standard error of the fold-by-fold differences.** A light noise filter; parts 1 and 3 do most of the guarding.
3. **It wins at least 6 of the 8 folds.** By luck alone that happens about 14% of the time (37 in 256). A tie counts as a loss.

To check once LightGBM runs: its seed-to-seed noise should be well below 0.01. If it isn't, the number of seeds is decided before any change is tried.

## Step 6: LightGBM on lag features (user)

One model for all series or one per series: **global first**, then per family, then per series, as changes (decision 11). Holidays as two flags, `day_off` and `event` (decision 12); the first 42 days of history dropped from training (decision 13). Series with no sale in a fold's training days: no training rows, forecast 0; stopped series kept (decision 14).

Features: lags, rolling means, day of week, month, holidays and promotions. Open question to answer first: which lags exist for the 16th day of a window? **Answer:** only `lag_16` and older, since day h knows sales only up to h days back. **Chosen:** one feature set with lags ≥ 16 (option A, decision 10).

**Result, global model (decision 15: defaults, 100 trees):** 0.458 against 0.506 for the best baseline, a gain of 0.048 (required 0.01; SE of the paired differences 0.012). Wins all 8 folds: **kept**. No prediction was written before this run.

| Fold | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| LightGBM | 0.608 | 0.463 | 0.469 | 0.442 | 0.415 | 0.405 | 0.417 | 0.442 |
| Best baseline | 0.618 | 0.570 | 0.521 | 0.495 | 0.445 | 0.425 | 0.443 | 0.531 |

Fold 0 gains least (0.010). Store 52 opens on 2017-04-20, inside the window: both models forecast it 0 (no sale in training, decision 14), so its 528 rows score 3.108 for both. Without store 52, fold 0 is 0.441 vs 0.455 (gain 0.014).

**Seed noise (section 7).** The seed isn't idle with the defaults: LightGBM chooses each column's bin edges from a random sample of 200,000 rows (`subsample_for_bin`), so a different seed gives different split points. (Check on fold 7: with the edges from all rows, seeds 42 and 100 score exactly the same.) Five seeds (10, 30, 42, 70, 100) on all 8 folds:
- **Prediction:** the 8-fold mean moves about as much as one fold (~0.005), and fold 0 least.
- **Result:** one fold moves by 0.001 to 0.006 (max − min; std 0.0005 to 0.0030, fold 7 most, fold 5 least, fold 0 in the middle). The 8-fold mean moves by only 0.0008 (std 0.0003): 0.4568 to 0.4576. Both parts of the prediction were wrong.
- **So:** one seed per model is enough for the mean gain (noise ~0.0003 per model, against a required 0.01). The fold wins are less safe: a fold whose gain is under ~0.006 can flip with the seed.

Possible later changes, after the first model has a score:
- Lags that read days before a series' first sale set to NaN (late starters' first 42 days, decision 14).
- **"Days since the series' first sale"**, counted as of the cut-off. Rows with identical features get the average of what followed, so the rare cases lose: a late starter's first weeks (all-zero lags, yet it sells) look like long-stopped series. This feature describes history, so it's known at the cut-off, and it separates young series from old ones. Not possible: a "stopped" or "open" flag for the window days. A stop inside the 16-day blind spot isn't known at the cut-off, and setting the flag from the window's sales would be a leak (decision 12's rule).
- **Early stopping** instead of a fixed 100 trees (decision 15): per fold, hold back the last 16 training days, find the best tree count on them, then refit on all training days with that count. Random held-back rows would sit between training days of their own series, an easier test than a blind 16-day forecast.
- **Recent lags (from step 7):** the global model's nearest lag is 16 days back, so on the first window days it never sees the last 15 days of sales. Two ways to use them: **direct** (16 models, the one for window day h uses lags ≥ h) or **recursive** (one model with short lags; each predicted day is fed into the next day's lags, so an early error carries on through the window).

Experiment: a hard override (no sale in the last N days, so forecast 0, with N found per fold from the days before the window) vs the model alone. It saves a little when a series stays at 0 and costs more when one comes back, so it's judged on the folds. Background: 53 series never sell, and 57 have had no sale in the last 30 days (finding 2).

## Step 7: classical methods (user, short)

Exponential smoothing and ARIMA on a few series, compared with the baselines and LightGBM on the same folds.

Series (decision 16): store 44 GROCERY I (high-volume, steady), store 43 LIQUOR,WINE,BEER (promotion-driven), store 34 LAWN AND GARDEN (low-volume, many zeros).

**Holt-Winters** (decision 17: log1p, damped additive trend, additive weekly season, Dec 25 and Jan 1 filled with the value 7 days earlier), scored per series over the 8 folds against the saved predictions of the best baseline and LightGBM (the global model, trained on all series).

**Prediction (user):** LightGBM wins overall. On store 43 LIQUOR,WINE,BEER it has the advantage, because it sees `onpromotion` and the promotions come on irregular dates; on the other two series, the two models score about the same.

**Result (8 folds per series; mean RMSLE, and folds Holt-Winters wins):**

| Series | Holt-Winters | LightGBM | Best baseline | HW wins vs LightGBM | HW wins vs baseline |
|---|---|---|---|---|---|
| store 44, GROCERY I | **0.130** | 0.166 | 0.138 | 6 of 8 | 6 of 8 |
| store 43, LIQUOR,WINE,BEER | **0.724** | 0.784 | 0.815 | 5 of 8 | 6 of 8 |
| store 34, LAWN AND GARDEN | 0.679 | **0.638** | 0.674 | 3 of 8 | 5 of 8 |

With one series and 8 folds, 3 or 5 wins is within coin-flip range. The prediction holds only for store 34 (about the same). Store 44: Holt-Winters is clearly better (22% lower mean). Store 43: LightGBM sees the promotions and still doesn't come out ahead (Holt-Winters has the lower mean, 5 wins).

**Why:** recency. Holt-Winters is fitted up to the day before the window, so its level, trend and season start from where the series is now. LightGBM's nearest lag is 16 days back (decision 10: one model for all 16 window days), so on the first window days it misses the last 15 days of sales, and that can outweigh the promotion columns. This points to a LightGBM change (recent lags, direct or recursive; see step 6's list), not to replacing it: Holt-Winters needs one fit per series, from its own past only.

**SARIMA (1, 0, 0)(0, 1, 1)₇ on store 44 GROCERY I** (decision 18: orders read from the ACF/PACF of the 365 days before the first fold), same folds, against Holt-Winters' 0.130.

**Prediction (user):** about the same as Holt-Winters. Both are fitted up to the day before the window, both keep a memory of the recent past, and both work from the weekly pattern.

**Result:** SARIMA **0.129** against Holt-Winters 0.130 (LightGBM 0.166, best baseline 0.138), and it beats Holt-Winters on 5 of 8 folds: about the same, as predicted. The two classical models differ in form but use the same information (the series' own past, up to the day before the window), and that, not the model family, is what separates them from LightGBM here.

## Step 8: Kaggle submission (not possible)

The competition is invitation-only, so nothing can be submitted; the leaderboard's scores are on the test period (2017-08-16 to 08-31), whose labels we don't have, so they can't stand in for ours. Decision 19: close the problem on CV. The final result is the step 6 global LightGBM, **0.458** over the 8 windows (best baseline 0.506). There is no untouched test number: all 8 windows were used for decisions.

Rejected: building the test forecast without a score (a mistake in the test features would stay silent), and the recent-lags LightGBM first (more depth in a problem whose lessons are already in; judged on folds used many times).
