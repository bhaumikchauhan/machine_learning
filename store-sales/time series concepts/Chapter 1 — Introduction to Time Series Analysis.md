# Chapter 1 — Introduction to Time Series Analysis
### Summary Notes

---

## 1. Why Time Series Analysis Matters

- Time series analysis is a **highly important topic for Data Analysts and Data Scientists**, yet it is one of the areas many learners **ignore while preparing for jobs**.
- **Almost all data inside companies is time series data** — companies maintain historical records, and the analyst's job is usually to analyze that time-stamped data.
- The series is designed for both **aspiring** and **working** data professionals, covering concepts **from basic to advanced level**, so you can solve real-world time series problems.

---

## 2. What Time Series Analysis Is *Not*

A very common misconception:

> ❌ Learning ARIMA / SARIMA → applying it on data → producing a forecast → calling it "done."

**That is not time series analysis.** Real time series analysis also requires:

- **Understanding the data** — identifying *patterns*, *trend*, *seasonality*, and *how to detect them*.
- **Deciding the order of the model** (which model and what p/d/q order fits the data).
- **Validation criteria** — knowing *whether the model's forecast is actually correct or not*.
- **Preprocessing and cleaning** the data properly before modeling.

---

## 3. Course Goals / Learning Outcomes

By the end of the course you will be able to:

1. Understand the **core concepts and characteristics** of time series data.
2. **Preprocess and clean** time series data effectively.
3. Visualize and apply statistics: **trend, seasonality, decomposition, autocorrelation**.
4. **Build and evaluate forecasting models** (ARIMA, SARIMA, VARMA, smoothing methods).
5. Build a **complete end-to-end time series project** to add to your portfolio.
6. Do all of this **practically using Python**, on real-world data.

### Why preprocessing matters (example from the video)
Many people work on time series data without knowing how to clean it. For instance, if you get raw data with **missing values** and a very large dataset, the natural instinct is to **delete the rows with missing values** — but **you must not do that in time series**:

> Deleting the record of even a single day **breaks the continuity** of the series and creates a **gap/break** in the time axis.

So the course covers how to handle: **missing values, outliers, scaling, and resampling**.

---

## 4. About VARMA (a term many don't know)

- For **univariate** data → use **ARIMA / SARIMA**.
- For **multivariate** data (multiple related series) → you need a **VARMA model**, i.e. **Vector AutoRegressive Moving Average**.

---

## 5. Full Curriculum Covered in the Series

### Topic 1 — What is Time Series Data?
- Definition
- Real-life examples
- **Characteristics** of time series data
- The **main goal** of time series analysis

### Topic 2 — Time Series Decomposition
- Decomposing a series into: **Trend, Seasonality, Cyclic component, Residual (Noise)**
- Cyclic components explored as **economic cycles** and **business cycles**
- **Types of decomposition models:**
  - **Additive**
  - **Multiplicative**
  - → *When to apply which?* Decided by looking at the shape/behavior of the time series plot.
- **STL Decomposition** (Seasonal-Trend decomposition using **Loess**) and how it **differs from Classical Decomposition**
  - Classical decomposition = the traditional method
- **Comparison of Classical vs STL**, and how to **choose the right decomposition method** for a given type of data.

### Topic 3 — Stationarity *(highlighted as a very important topic)*
- **Why do we need stationarity?**
  - Many people apply ARIMA/SARIMA and check stationarity **without knowing why**.
  - **Interviews focus heavily on the "why"** behind each step — so you need a proper conceptual answer, not just code.
- **Types of stationarity:**
  - **Strict Stationarity**
  - **Weak Stationarity**
- **Testing:**
  - Weak stationarity → **ADF Test** and **KPSS Test**
  - Strict stationarity → **KS Test**
  - Which one is required vs. when weak stationarity is sufficient (use-case based decision).
- **Making a time series stationary:**
  - **Differencing** (first order & second order)
  - **Transformations** — Log, Power, **Box-Cox**
  - **Detrending**
  - **Linear Moving Average**
  - **Seasonal adjustment**
  - → How to **choose the best method** when your data is not stationary.

### Topic 4 — White Noise and Random Walk
- Characteristics of both
- **Difference between white noise and random walk**
- How to **identify/identify-test** whether your time series is white noise or a random walk.

### Topic 5 — Time Series Forecasting Models
- **AR** — AutoRegressive
- **MA** — Moving Average
- **ARIMA** — AutoRegressive Integrated Moving Average
- **SARIMA** — Seasonal ARIMA
- **VAR**, **VMA**, **VARIMA** — Vector AR, Vector MA, Vector ARIMA

### Topic 6 — Smoothing Methods
- **Why smoothing is needed** (importance of smoothing)
- **Moving Averages:**
  - Simple Moving Average (SMA)
  - Weighted Moving Average (WMA)
  - Exponential Moving Average (EMA)
- **Exponential Smoothing:**
  - **Choosing α (alpha)** — which use case requires which alpha value to get a smoother, more accurate result
  - **Single Exponential Smoothing (SES)**
  - **Holt's Linear** → Double Exponential Smoothing
  - **Holt-Winters** → Triple Exponential Smoothing
- **Difference between Exponential Moving Average and Exponential Smoothing**

### Topic 7 — Granger Causality Test
- Performed **mainly for vector models** (multivariate series).

### Topic 8 — Autocorrelation & Partial Autocorrelation (ACF & PACF)
- What **ACF** and **PACF** are, and the **difference between them**
- How to **identify model order (p, d, q)** and the model type directly from **ACF/PACF plots** — whether the series is autoregressive, moving average, or ARIMA.
- **Practical/business reason this matters:**
  - A naive approach is to apply *all* models and pick the one with the best accuracy — but that is **very expensive computationally** (heavy use of compute resources).
  - Company data can be **daily, minute-level, second-level, even millisecond-level** — applying all models one by one on such data becomes extremely costly.
  - ✅ Correct approach: **first understand the time series data**, then narrow it down to **2–3 candidate models** using ACF/PACF.

### Topic 9 — Model Evaluation Metrics
- **MAE** — Mean Absolute Error
- **MSE** — Mean Squared Error
- **RMSE** — Root Mean Squared Error
- **MAPE** — Mean Absolute Percentage Error
- **AIC** and **BIC** — Information Criteria
- → Used to decide **which model performs better**.

### Topic 10 — Data Preprocessing
- Handling **missing values**
- Making data **stationary** (covered in the Stationarity topic)
- Handling **outliers**
- **Resampling**:
  - Converting **seconds → minutes**, **daily → monthly**, **monthly → quarterly**, etc.
  - **Down-sampling** and **Up-sampling** (e.g., sometimes quarterly data must be converted to monthly, or monthly to daily)

---

## 6. Key Takeaways

| Idea | Takeaway |
|---|---|
| Scope | Time series analysis ≫ forecasting; it includes understanding, cleaning, modeling, and validating. |
| Cleaning | Never naively drop rows with missing values in time series — it breaks continuity. |
| Modeling | Use ACF/PACF to shortlist models instead of brute-forcing all models (compute cost). |
| Stationarity | Know *why* it's required and *which* transform/differencing method to use — a favourite interview topic. |
| Tooling | Everything is implemented practically in **Python**,