# Chapter 8 — White Noise | Random Walk | Ljung-Box Test
### Summary Notes

---

## 1. Why This Topic?

> Many people **do time series analysis** but **don't even know the terms "White Noise" and "Random Walk"**.
> And some people **do know them but get confused** about what actually white noise and random walk are.

*(Stationarity, stationarity tests, and how to make data stationary — all completed in previous chapters.)*

---

## 2. White Noise

> **Definition:** White noise is a time series data that has **NO pattern, NO trend, and NO seasonality**.

If you have a time series where **you can't see any pattern, trend, or seasonality** → it may be white noise.

### Properties of White Noise (all 3 must hold)
| # | Property |
|---|---|
| 1 | **Same (Constant) Mean** |
| 2 | **Constant Variance** |
| 3 | **No Autocorrelation** |

> If **these three properties match** a time series → that time series is **White Noise**.

### What is Autocorrelation?
> **Autocorrelation** = Does **today's value depend on yesterday's value**, or the value before that, or before that?
> In other words: **Is today's value correlated with its own past values?**

So a time series in which:
- There is **no correlation at all**
- **Variance is constant**
- **Mean is constant**

→ That is **white noise time series data**.

### 🚫 Consequence
> For white noise data, **there is no need to go to the next step — you shouldn't even analyze it.**
> It is **completely random**. There is **no benefit in predicting random things** — even if you get a prediction, **it will only be noise**; there will be **no relationship with the original data**.
> ➡️ **White noise is a completely random series that we cannot predict.**

### Example — Coin Flip 🪙
> Imagine you are flipping a coin over a sequence of time. **Tail or Head** — this is a **completely independent event**.
> - Current value came Tail
> - Before that Head came
> - Then again Head
> - Then again Head
>
> Each outcome is **completely independent** — **not dependent on past values at all**.
> ➡️ The time series data you extract from such observations will be **completely white noise**.

---

## 3. Random Walk

> **Definition:** Random walk is a **cumulative pattern**.

**What is a cumulative pattern?**
> Today's value **heavily depends on yesterday's value**.
> - Today's value = Yesterday's value + something
> - Then next = previous value + something
> - In this manner, cumulative values are produced.

### Formula
```
Yt  =  Y(t-1)  +  Error_Term
```
> In **most cases**, the **error term in a random walk is white noise** data.
> ➡️ Your **current value = yesterday's value + some error term**.

### ✅ Random Walk IS Predictable
> Random walk is **predictable** because its value has **correlation with the past value**.

### Best Example — Stock Prices 📈
> The **single best example of random walk is stock prices.**
> - **Today's value** depends heavily on **yesterday's value**
> - **Tomorrow's value** depends on **today's value**
> - In this same manner you get a **cumulative pattern in stock prices**

### Characteristics of Random Walk
| Property | Detail |
|---|---|
| **Mean** | **Changes over time** ❌ |
| **Variance** | **Changes over time** ❌ |
| **Stationarity** | **Completely NON-STATIONARY data** |
| **First Difference** | ✅ **The FIRST DIFFERENCE is STATIONARY** |
| **Patterns** | **Not predictable** (while non-stationary) |

> **Because it is non-stationary, the patterns you see are non-predictable.**
> ➡️ **First we make it stationary using differencing, and only THEN can we predict it.**

---

## 4. Side-by-Side Comparison

| | **White Noise** | **Random Walk** |
|---|---|---|
| **Plot appearance** | Completely **random values** — data looks like anything came randomly | Each value is **connected to its past value** → cumulative pattern |
| **Mean** | **Constant** | **Changes over time** |
| **Variance** | **Constant** | **Changes over time** |
| **Autocorrelation** | **None** | **Present** (strongly dependent on past value) |
| **Pattern / Trend / Seasonality** | **No pattern at all** | Cumulative pattern present |
| **Stationary?** | ✅ Yes (weakly stationary) | ❌ Completely **non-stationary** |
| **Predictable?** | ❌ **No — completely random, cannot be predicted** | ✅ **Yes**, but **only after making it stationary** via differencing |
| **Formula** | — | `Yt = Y(t-1) + error term` (error ≈ white noise) |
| **Example** | Coin flip (heads/tails) | Stock prices |

---

## 5. Three Methods to Identify White Noise vs Random Walk

### Method 1 — Visual Inspection 👀
> **Directly plot the chart** of the time series data and visually check:
> - Is the **mean constant**?
> - Is the **variance constant**?
> - Is there **any correlation** or not?

### Method 2 — ACF & PACF Plots 📊
> You can use **ACF (Autocorrelation Function)** and **PACF (Partial Autocorrelation Function)** plots.
> This is also a **very important topic in time series analysis**, because it will help you:
> - **Choose the ORDER of the model**
> - **Predict whether the series is white noise or a random walk**
>
> *(These two topics are covered later in the series.)*

### Method 3 — Ljung-Box Test 🧪

> **This test is used to check AUTOCORRELATION.**

```python
from statsmodels.stats.acorr_ljungbox import ...   # imported from statsmodels
```

**Steps:**
1. Import the function from **statsmodels**
2. **Define the number of lags** — from how many lags you want to check the autocorrelation
3. **Pass the series** to the function

---

## 6. Ljung-Box Test — Hypotheses & Decision

| | Statement |
|---|---|
| **H₀ (Null Hypothesis)** | There is **NO autocorrelation** in the data |
| **H₁ (Alternative Hypothesis)** | There **IS autocorrelation** in the data |

### Decision Criteria
```
IF p-value  <  0.05
   → REJECT H₀, ACCEPT H₁
   → There IS autocorrelation in your data
   → Data is a RANDOM WALK

IF p-value  >  0.05
   → Do not reject H₀
   → There is NO autocorrelation
   → Data is WHITE NOISE
```

### Python Demo
1. **Generate random values** for **white noise**
2. **Generate random values** for **random walk**
3. Write **plotting functions**
4. **Perform the Ljung-Box test** on both (defining the lag and passing the series)

**Observation:** White noise chart → constant mean, constant variance, no relation. Random walk chart → cumulative pattern, values connected to past values, both mean and variance changing over time.

---

## 7. Quick Revision Table

| Concept | Key Point |
|---|---|
| **White Noise** | No pattern, no trend, no seasonality |
| **White Noise properties** | Constant mean + Constant variance + **No** autocorrelation |
| **White Noise predictability** | ❌ Completely random — **cannot be predicted**, don't even analyze it |
| **White Noise example** | Coin flip sequence |
| **Random Walk** | **Cumulative pattern** — `Yt = Y(t−1) + error term` |
| **Random Walk error term** | Mostly **white noise** |
| **Random Walk predictability** | ✅ Predictable (autocorrelation exists), **but only after differencing** |
| **Random Walk mean/variance** | Both **change over time** → **completely non-stationary** |
| **Random Walk first difference** | ✅ **Stationary** |
| **Random Walk example** | **Stock prices** (best example) |
| **3 identification methods** | ① Visual plot ② ACF & PACF plots ③ **Ljung-Box Test** |
| **Ljung-Box H₀** | No autocorrelation |
| **Ljung-Box H₁** | Autocorrelation exists |
| **Ljung-Box p < 0.05** | → Autocorrelation exists → **Random Walk** |
| **Ljung-Box p > 0.05** | → No autocorrelation → **White Noise** |

---
---