# Chapter 5 — Stationarity in Time Series Analysis
### Summary Notes

---

## 1. What is a Stationary Time Series?

> **A time series data becomes stationary when its Mean, Variance, and Autocorrelation are CONSTANT over time.**

In other words:
> If the **mean, variance, and autocorrelation** of a time series data **are not changing**, then we call that time series data **stationary**.

---

## 2. The 3 Properties of Stationarity

### ① Constant Mean
- The **mean stays the same** across the series.
- You can also understand it as: **there is NO trend**.
- **Visual check:** In a plot with **time on the X-axis** and values on the Y-axis, if you compute the mean, it comes out **constant**.
- Future data will look **similar in the same way** — i.e., the series doesn't drift up or down.

### ② Constant Variance
- **Variance = spread** of the data.
- If you look at the spread, it remains **equal over time** for every section.
- The data appears **evenly distributed / constant spread** across the whole timeline.

### ③ Constant Autocorrelation
- **Autocorrelation = correlation of the series with itself.**
- **Simple visual test:** if **one section of the data is similar to another section**, then stationarity exists there.

---

## 3. Why Do We Need Stationarity?

> ⚠️ Most people who apply **ARIMA / SARIMA** models simply **check for stationarity and make the data stationary — without knowing WHY**. And applying ARIMA/SARIMA to forecast is *not* time series analysis; it's much more beyond that.

### Reason 1 — Makes the statistics consistent across sections
- If **mean is constant, variance is constant, and autocorrelation is constant**, then **one section of the data resembles the next section**.
- Example: suppose you have **Year 1 data, Year 2 data, Year 3 data**. Once you make them stationary, their **statistics and autocorrelation become the same**.

### Reason 2 — Better future forecasting
- Once statistics are consistent, when you generate forecasts you get values whose **statistics are similar to the past values**.
- That's how we predict future values **better** — the forecast will be **close to our past values**, rather than the series going far away and the forecast jumping completely off.
- Contrast: if your values are **increasing heavily and differ a lot from past values**, forecasting becomes unreliable.

> 🎯 **Forecasting becomes easier because the model assumes the same statistics over time.**

### Reason 3 — ⭐ Forecasting models REQUIRE stationary data *(Most important point)*
> The forecasting models we will study later — **ARIMA, SARIMA** — **assume that the data is already stationary**, to make prediction easier.

> **Forecasting models require a stationary data.**

### Hence:
Non-stationary time series data is **first converted to stationary** using techniques we'll study next:
- **Differencing**
- **Transformation**
- **Detrending**
- **Removing Seasonality**

---

## 4. Types of Stationarity

Stationarity is of **two types**:

### ① Weak Stationarity
Has the standard stationarity properties:
- **Constant Mean**
- **Constant Variance**
- **Constant Autocorrelation**

### ② Strict Stationarity ⭐
> **Strict Stationarity exhibits the properties of Weak Stationarity**, **PLUS**:
> **The Joint Distribution remains unchanged (invariant) under any shift along any time period.**

**Meaning:**
- If you compute the **joint distribution** at one time period and at another time period **for the same time series data**, both should come out **equal**.

**The key distinction:**
| | Weak Stationarity | Strict Stationarity |
|---|---|---|
| Constant mean, variance, autocorrelation | ✅ Required | ✅ Required |
| Joint distribution | ❌ **CAN change** | ✅ **Must remain unchanged** |

**Mathematical notation:**
Let
```
Series 1: ( y_t1 , y_t2 , ... , y_tn )
Series 2: ( y_t1+k , y_t2+k , ... , y_tn+k )     ← shifted by k days/periods
```
> If the **joint distribution of both is the same**, then the data follows the **properties of Strict Stationarity**.

---

## 5. Understanding Mean & Variance in Stationarity (3 Figures)

Three figures were used to show the combinations of stationary/non-stationary mean and variance.

### **Figure 1 — Stationary Mean & Stationary Variance** ✅
- The **variance** is shown by the outer boundary line, the **mean** by the middle line.
- **Variance is stationary** and **mean is stationary**.
- Label: *Stationary Mean, Stationary Variance*

### **Figure 2 — Stationary Variance, Non-Stationary Mean** ❌
- The **spread of the data is similar / evenly distributed / constant over time** → **stationary variance**
- But the **mean suddenly increases and then decreases** → **non-stationary mean**
- Label: *Mean dependent on time* (the mean changes over time)

### **Figure 3 — Stationary Mean, Non-Stationary Variance** ❌
- **Constant mean**
- But the **spread is very large at first and then decreases over time**
- → **Stationary mean, Non-stationary variance**
- Labels: *Variance dependent on time*, *Covariance dependent on time* (spread is much larger here compared to the other variances)

---

## 6. Weak vs Strict — Visual Difference

### Weakly Stationary Data
- The data has **constant mean** and **constant variance** over time.
- **BUT:** if you take both sections and compute their **joint distribution**, they will come out **different**.
  - Mean constant, variance constant, but then it **changes a little bit again** later
  - That residual change is what **brings it under weak stationarity only**
- ➡️ It **is stationary (weak)**, but it does **NOT exhibit strict stationarity**.

### Strictly Stationary Data
- Look at the same kind of figure, but here:
- **Constant variance**, **constant mean**, and **every part is similar to every other part** of the time series data.
- Along with all the **properties of weak stationarity**
- ➡️ This is **Strict Stationarity**.

---

## 7. 🎯 Use Case: When is Strict Stationarity Required?

| Scenario | What you need |
|---|---|
| The time series data you use is of **short span** — e.g., you **have 6–7 years of data but you are modeling only 2–3 years of it** | **Strict Stationarity** is required — you must make the data strictly stationary |
| You want to model/forecast using the **ENTIRE distribution** | **Complete (strict) stationarity** is required |

### Example of "entire distribution"
> Suppose a company started in some particular year. Everything from **then till now** — its sales, or the stock price — if you have to **model or forecast** it, you must look at the **complete distribution**:
> - How it **evolved from starting to end**
> - How the **values were at the beginning**, in the **middle**, and **later**
> - Whether it went **up or down**
>
> For that, you need to make the data **completely stationary** — only then will your forecast come **much closer to the actual values**.

---

## 8. What Comes Next
- How to **check whether a time series data is stationary**
- **Weak stationarity** and **strict stationarity** each have **their own separate tests**
- Then: how to **convert non-stationary data into stationary data**

---

## 9. Quick Revision Table

| Concept | Key Point |
|---|---|
| **Stationary data** | Mean, Variance, Autocorrelation are **constant over time** |
| **Constant mean** | No trend; series doesn't drift |
| **Constant variance** | Spread remains equal over time |
| **Constant autocorrelation** | One section resembles another section |
| **Why needed** | ① Consistent statistics ② Better/closer forecasts ③ **ARIMA/SARIMA assume stationary data** |
| **Weak stationarity** | Constant mean + constant variance + constant autocorrelation |
| **Strict stationarity** | Weak properties **+** **joint distribution unchanged** under any time shift |
| **Formula (strict)** | `(y_t1, …, y_tn)` and `(y_t1+k, …, y_tn+k)` must have the **same joint distribution** |
| **Non-stationary cases** | Mean dependent on time; Variance/covariance dependent on time |
| **Short-span modeling / full-distribution modeling** | Requires **Strict** stationarity |
| **Fixes (next chapter)** | Differencing, Transformation, Detrending, Seasonality removal |

---
---