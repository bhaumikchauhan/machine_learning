# Store Sales feature notes

Decisions and why, numbered, for [plan.md](plan.md). Task: forecast 16 days of sales for 1,782 series (54 stores × 33 families). Scored by RMSLE.

## Decisions

### 1. Validation copies the test setup

The test is the 16 consecutive days right after the training data ends, for all 1,782 series. So each validation fold is 16 consecutive days of all series, trained only on the days before it. Several windows rather than one, for two reasons. First, they cover more situations (holidays, promotions, oil moves). Second, they measure noise, so a gain between two models can be told apart from luck, fold by fold. The number of windows and their spacing are decided at step 2.

**Chosen (step 2): 8 windows back to back,** the newest ending on 2017-08-15 and the oldest starting on 2017-04-10. Each window trains on every day before its first day and forecasts all 16 days blind from that cut-off, as the test does. Reasons: the windows are recent, so they look like the test's conditions. 8 folds also give a real fold-by-fold comparison (4 would be too few to judge noise). Rejected: windows from earlier years' summers, which train on less data from before many stores and families existed. Also rejected: monthly windows over a year, whose far-off windows look least like the test. Known oddity: 32 series start selling on 2017-04-20, inside the oldest window (decision 3).

Built in `01_folds.ipynb` and saved to `folds.csv` (`fold, start_date, end_date`; fold 0 is the oldest, so fold numbers follow time and each fold trains on more data than the one before). `split(train, folds, fold)` lives in `store_sales.py`, so every notebook uses the same split.

### 2. Christmas rows are added as missing, and lags are taken by date

train.csv has no rows for 2013–2016-12-25, because the stores are closed. Shifting a series by 7 rows would then reach 8 days back on the days after Christmas, which is a different weekday. That matters because sales follow the weekday (Sunday is about 1.6× Thursday). So each series goes on the full calendar first, and Christmas sales are NaN. A 0 would be true (nothing was sold), but it would drag the next week's lags and rolling means down for a closure that isn't demand. Filling it would mean training on made-up sales. LightGBM handles NaN, and rolling means skip it. Christmas rows aren't training targets, since Kaggle never asks for them.

### 3. Rows before a series' first sale are not training rows

805 series first sell more than 30 days after 2013-01-01: 333 of them on 2014-01-02 (families added to the records), others in groups of about 30 (new stores). Their earlier zeros mean "not on sale yet", not "no demand". As training rows they would teach the model that rows like these sell 0, which drags its forecasts down. Open for step 2: "first sale" must be found only from the days before each fold's window, or the training set would know a series starts selling inside the window.

### 4. The model is trained on log1p(sales)

Over the last year, a GROCERY I series sells 4,620 a day on average and a BABY CARE series 0.25 (finding 3). Trained on raw sales, squared errors on the big families would swamp the loss, and the small families would be fitted badly. RMSLE weighs relative errors, so a small family counts as much as a big one. With log1p(sales) as the target, the training loss (squared error) is what Kaggle scores. It's log1p rather than log because 31% of rows are 0. Predictions go back with expm1 and are clipped at 0.

### 5. Same-day transactions are not a feature

`transactions.csv` ends on 2017-08-15 and has no rows for the 16 test days. On the validation folds it would be present (the folds are inside the training period), so it would give a good CV score that the test can't reproduce: leakage across time. Past transactions are allowed only if they are older than the window's first day (same question as the lags in step 6).

### 6. Oil prices inside the window are allowed (Kaggle's data has them)

`oil.csv` runs to 2017-08-31, so it covers the test days, and every fold's window too. A real forecast made on 2017-08-15 wouldn't know the price on 08-25. The user chose to use them anyway, since Kaggle provides them: folds and test then see the same kind of data, so CV still predicts the Kaggle score. The cost: as built, the model can't run for real. A deployable version would use oil only up to the window's first day. The expected gain is small either way, because oil acts on sales slowly, through the economy.

### 7. Holidays are joined by date and location

`holidays_events.csv` has a `locale`: National (174 rows, every store), Regional (24, `locale_name` is a state), Local (152, `locale_name` is a city). Joined by date alone, a local holiday would flag all 54 stores. The test window's only holiday is local (Ambato, 2017-08-24, stores 23 and 50). So national holidays join on date; regional ones on date + `stores.state`; local ones on date + `stores.city`. How to encode them (one column per type, or one flag) is left for step 6, along with the 12 rows marked `transferred` (the day off moved to another date).

**Encoding:** decided in step 6 (decision 12).

### 8. The scorer logs negative predictions, then clips them at 0

Sales can't be negative, and a model on the log scale can still output slightly below 0 after expm1 (−0.1 → −0.095). `rmsle` also scores models not trained on the log scale. So it reports how many predictions are negative and how far below 0 they go, then clips them at 0 before scoring. Silent clipping would hide a model that keeps going negative; raising an error would stop every run over a tiny −0.01.

### 9. The keep rule

Written before any change was tried (plan.md step 5, `keep_rule` in `store_sales.py`). A change is kept only if its mean gain is at least 0.01 RMSLE and at least 0.5 × the standard error of the fold-by-fold differences, and it wins at least 6 of the 8 folds (a tie counts as a loss). Why 0.01: on the log scale it means forecasts about 1% closer, the smallest improvement worth the extra code. A first guess of 0.002 had no reason behind it and was replaced. Why 6 of 8: a change with no effect gets there by luck about 14% of the time, and the gain conditions cut that further. Why 0.5 SE: a light filter, since the other two parts carry most of the weight. For scale: the 4-week weekday average against the 7-day moving average gains 0.0029 and wins 4 of 8, so it would not be kept.

### 10. LightGBM uses lags of 16 days or more (option A)

At the cut-off, window day h knows sales only up to h days back, so day 16 knows nothing newer than `lag_16`. Options were: A, one model with lags ≥ 16 only; B, one model per window day (lags ≥ h); C, recursive (feed predictions back as lags); D, features computed as of the cut-off, with "days ahead". A was chosen first because it's the simplest to build and to check for leakage: ordinary per-row features, built once by shifting by date. Its cost is that early window days ignore their most recent 15 days. It still adds what no baseline has: the window days' promotions (known in advance) and holidays. B or D can be tried later as changes under the keep rule.

### 11. One global model first, then per family, then per series

Simplest first: one LightGBM for all 1,782 series, with store and family as features. A tree can still split on family, so groups can be treated differently. It also lets quiet series (BABY CARE: 86% zero days) borrow weekly and holiday patterns from busy ones. Later changes under the keep rule, in order of complexity: one model per family (33 models), then one per series (1,782, about 1,500 rows each). The user's earlier stock-returns project found a global model and per-stock models gave similar results.

### 12. Holidays become two 0/1 columns: day off, and event

The join stays as in decision 7 (by date and location). Two columns:
- **`day_off`** = 1 for `Holiday`, `Bridge`, `Additional` and `Transfer` rows, and 0 for `Work Day` (people work as normal). A row with `transferred = True` gives 0, because its official date was a working day; the day off is the matching `Transfer` row.
- **`event`** = 1 for `Event` rows (Mother's Day, World Cup matches, the weeks after the April 2016 earthquake). Events aren't days off, but they move sales both ways: the Ecuador–France World Cup match 0.69× a normal same weekday, the earthquake +5 days 1.72×.

Why two columns, not one 0/1/2 column with a 3 for "both": 6 dates have an event and a day off together. A value of its own would be learned from those 6 dates only, while two flags learn each effect from all its own days (about 200 days off, 56 events). A store-day that is both just has both set. A wrong assumption was corrected along the way: stores don't close on holidays. On the 78 national days off in train.csv, total sales are a median 1.11× a normal same weekday, higher on 56 of them. Also kept as a rule: a feature is never set from that day's own sales, which test days don't have.

### 13. The first 42 days of history are not training rows

On the full calendar, the lags of a series' first days have nothing to read: `lag_16` is NaN for the first 16 days, `lag_42` for the first 42. Validation and test rows never have these NaNs, since their lags reach at most 42 days back from April–August 2017. So rows whose `lag_42` is NaN because the history is too short (2013-01-01 to 2013-02-11) are dropped: 1,782 × 42 ≈ 75,000 rows, 2.5%, all from the oldest data. Training rows then look like the rows the model predicts. Rejected: keeping them, which would teach a "missing lag" branch that is never used; dropping only the first 16 days, which keeps partial NaNs that never come up again. The Christmas NaNs are a different case. They come back every year, leave a row's other lags intact, and stay (decision 2).

### 14. Never-sellers: dropped from training and forecast 0; stopped series kept

Per fold, a series with no sale at all in the fold's training days gets no training rows (decision 3's rule, applied per fold) and a forecast of exactly 0. That's the 53 that never sell; in fold 0 also the 32 series of store 52 (open on 2017-04-20, mid-window); in folds 0–5 also store 6 BABY CARE (first sale 2017-07-10). For the real test it's exactly the 53, since every other series sold before 2017-08-15. Why a rule rather than the model: their answer is known (no sale in 4.5 years), and a model gives close to 0 but not exactly 0. Their rows would only repeat what the stopped series already teach.

**Stopped series keep their rows after the last sale.** Those zeros are real, and they are what teaches "all lags 0, so the next days are 0". Without them, the main rows with all-zero lags would be the late starters' first 42 days after opening. Their lags still read the days before the opening, so they teach "all lags 0, so the series sells", and the model would forecast too high for stopped series. Found on the way: those late-starter rows are a feature problem of their own (lags that read days before a series existed). A possible later change: set such lags to NaN.

### 15. LightGBM settings for the first run: defaults, 100 trees, sklearn API

`LGBMRegressor` (the sklearn-style API, chosen for its familiar fit/predict shape; the native `lgb.train` builds the same trees). All parameters at their defaults (100 trees, learning rate 0.1, `num_leaves` 31, `min_child_samples` 20, no row or column sampling), plus `random_state` (needed for the seed noise in section 7) and `verbose=-1`. Why defaults: the first question is whether LightGBM beats the best baseline (0.506) at all, and every setting tuned on the 8 folds is one more choice fitted to them; changes go through the keep rule one at a time. `store_nbr` and `family` are converted to pandas `category` once, on the whole table, before any split: then every fold's training and validation rows share one category list. `store_nbr` must be a category: as a number, a split like "store ≤ 27" groups stores by when they were numbered.

Why no early stopping yet: it would need its own held-back part per fold, built like the folds (the last 16 training days, not random rows, see concepts.md), and a refit on all training days. Parked as a later change.

### 16. Classical models on 3 series, one of each type

Holt-Winters and SARIMA are fitted one series at a time, from its own past only, and SARIMA's orders are read from each series' ACF and PACF, so they run on a few series, not all 1,782. All three have full history (first sale in the first 30 days, never 4 weeks without a sale), so history isn't what separates the models:
- **High-volume and steady: store 44, GROCERY I.** The classical models' best case: if they lose here, they lose everywhere.
- **Promotion-driven: store 43, LIQUOR,WINE,BEER.** Their weak spot: promotions come on irregular dates (25% of days) and lift log1p(sales) by 0.48 over the same-weekday baseline, the largest of the full-history series. A model that sees only past sales can't know a promotion is coming; LightGBM gets `onpromotion`.
- **Low-volume, many zeros: store 34, LAWN AND GARDEN.** About 2.6 sales a day, 0 on 47% of days.

Chosen from `data_analysis.py candidates`, which uses only the two years before the first fold (2015-04-11 to 2017-04-09), so the choice doesn't depend on the validation windows.

### 17. Holt-Winters settings: log1p, damped additive trend, additive weekly season, closure days filled

- **Scale:** fitted on log1p(sales), forecasts turned back with expm1. An additive season on the log is a multiplicative one on sales (a Sunday +0.34 is about +40% for a small series and a big one alike), and log1p keeps the zeros.
- **Season:** additive, `seasonal_periods=7`.
- **Trend:** additive and damped. Over 16 days, a straight-line slope is the riskiest part of the forecast: a short rise just before the cut-off would be extended and overshoot by day 16. With damping the slope shrinks a little each day ahead; the damping factor is fitted, so a trend that really continues can stay nearly straight.
- **Smoothing parameters:** α (level), β (trend), γ (season) and φ (damping) are all estimated by `.fit()`, per series and per fold, from that fold's training days only (it picks the values with the most accurate one-day-ahead predictions on them). A steady series gets a small α, a jumpy one a larger α. Fixing them by hand would mean choosing them from the fold scores, which is tuning on the folds.
- **Closure days (option B):** December 25 is missing in every year, so "7 rows back" lands on the wrong weekday for a week after each gap and blurs the season. The row is inserted with the same series' sales 7 days earlier. January 1 (all stores closed, 0 sales in all 3 series) gets the same value instead of its 0: a 0 next to a normal level is a huge outlier on the log scale and would drag the level and season down for days. Neither day is ever in a validation window. January 1 is filled after December 25, because its date 7 days earlier is that December 25. 2013-01-01, the first day of the data, has no date 7 days earlier: it is dropped, so each series starts on 2013-01-02 (1,687 dates), rather than filled from 7 days later (an exception to the earlier-dates-only rule) or left at 0 (at the very start, where Holt-Winters sets its initial level and season). Rejected: inserting 0 (the outlier problem), or fitting only from 2016-12-26 on (fold 0 would get about 15 weeks of history).

### 18. SARIMA on store 44 GROCERY I only: (1, 0, 0)(0, 1, 1)₇ on log1p, orders read once

Fitted on store 44 GROCERY I only (reading the orders from real ACF/PACF plots is the skill; doing it for 3 series would repeat it). Same data preparation as Holt-Winters (decision 17: log1p, closure days filled, 2013-01-01 dropped), forecasts back with expm1.

The orders are read once, from the 365 days before the first fold (`data_analysis.py sarima`), so they don't depend on the validation windows; the coefficients are fitted per fold, from that fold's training days.
- **D = 1:** log1p(sales) isn't stationary (KPSS p 0.010, ADF p 0.102); after "minus 7 days ago" both tests say stationary (ADF p 0.000, KPSS p 0.100).
- **d = 0:** a first difference on top isn't needed, and an unneeded one adds a seesaw: today's value enters today's difference with + and tomorrow's with −, which turns the lag-1 ACF from +0.57 to −0.22.
- **p = 1, q = 0:** after D = 1, the PACF has one clear bar (0.57 at lag 1), then noise, while the ACF fades (0.57, 0.33, 0.15): AR(1).
- **P = 0, Q = 1:** at the seasonal lags the ACF has one clear bar (−0.50 at 7), then noise, while the PACF fades (−0.35, −0.20, −0.18, −0.17 at 7 to 28): seasonal MA(1).

### 19. No Kaggle submission: the problem closes on CV

The competition is invitation-only: submissions aren't open, and the leaderboard's scores are on the test period, whose labels we don't have. The final result is the global LightGBM's CV, 0.458 over the 8 windows against 0.506 for the best baseline. Because every window was used for decisions, there is no number from data that was never looked at; a real project would have kept the last window back for that. Not done: the test forecast without a score (a silent mistake in the test features couldn't be caught), and the recent-lags LightGBM (parked in plan.md).
