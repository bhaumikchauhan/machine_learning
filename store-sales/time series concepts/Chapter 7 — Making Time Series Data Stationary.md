# Chapter 7 — Making Time Series Data Stationary
### Differencing | Transformation | Detrending | Seasonal Adjustment
### Summary Notes

---

## 1. Recap & Objective

**Already covered:**
- Types of stationarity → **Weak Stationary**, **Strict Stationary**
- Testing methods → ADF, KPSS, KS tests
- How to identify if your data is weakly stationary, strictly stationary, or non-stationary

**This chapter:** Different **methods to convert a NON-STATIONARY time series into a STATIONARY one**, followed by Python implementation.

---

## 2. The 4 Methods

| # | Method | Purpose |
|---|---|---|
| 1 | **Differencing** | Most common method |
| 2 | **Transformation** | Stabilizes variance |
| 3 | **Detrending** | Removes trend component |
| 4 | **Seasonal Adjustment** | Removes seasonal component |

---

## 3. Method 1 — Differencing

> **Concept:** Find the difference between the **Current Value** and the **Past Value**.

**Notation:**
```
Current observed value  =  Yt
Past observed value     =  Y(t-1)
```

### 3.1 First Order Differencing
```
First_Difference = Yt  -  Y(t-1)
```
- The resulting value can be **positive or negative**
- Applied directly on the **original/normal values** of the time series

### 3.2 Second Order Differencing
```
Second_Difference = Y't  -  Y'(t-1)
```
- Applied **on the already-differenced values** (not on the original values)

### 3.3 When do you use second order?
> Sometimes you perform **first order differencing**, then **test** the data — and it **still doesn't become stationary**. In that case you perform **second order differencing**, which is applied **on the first-order difference**.

### 3.4 Worked Example

| Step | Operation | Result |
|---|---|---|
| **Original data** | 2, 6, 3, 5, … | — |
| **First order** | 1−2, 2−6, 6−3, 3−5, 5−(next), … | **−1, −4, 3, −2**, … |
| **Second order** *(if still not stationary)* | (−1)−(−4), (−4)−3, 3−(−2), … | Second order difference values |

> Note: The **first value will always be NaN** in first-order differencing (no past value available), and the **first two values will be NaN** in second-order differencing.

### 3.5 ⭐ Seasonal Differencing *(an additional point)*
> If your data is **seasonal** — i.e., it shows a **similar pattern in 12 months** — you can difference it **just like first/second order differencing**, but against the **seasonal lag**:

```
Seasonal_Difference = Current_Value  -  Value_12_periods_back
```
> Example: today's data minus the data from 12 months ago. In the same way, you can compute **differencing for seasonal data**.

---

## 4. Method 2 — Transformation

> **Purpose:** Transformation **stabilizes the variance** of the time series data.

**Recall from stationarity rules:** *Variance* is one of the properties. **If the data has very high variance, the data is also non-stationary.**

So if your data has **very high variance**, transformation can **stabilize the variance** and make it stationary.

*(Note: Differencing removes both the **trend** and **seasonality**.)*

### 4.1 Three Types of Transformation

| # | Transformation | What it does | Python |
|---|---|---|---|
| 1 | **Logarithmic (Log)** | Simply takes the **log of every value** → `log(data)` | `np.log(prices)` |
| 2 | **Power Transformation** | Applies a power to values, e.g. **square root** → `√(Yt + 1)` | `np.sqrt(prices)` |
| 3 | **Box-Cox Transformation** | The **combination of Power + Logarithmic** transformation | `from scipy import stats` → `stats.boxcox()` |

**Key point:** All three transformations are **mainly used to stabilize variance**.

### ⚠️ Box-Cox Restriction
> **Box-Cox requires ALL POSITIVE values.**
> If your time series data contains **negative values**, Box-Cox transformation **will not work**, because it only considers positive values.
>
> ➡️ **This is why DOMAIN KNOWLEDGE is very important** when you want to make a time series stationary.

---

## 5. Method 3 — Detrending

> **Purpose:** **Removing the trend component.**
> If the time series data has a trend component, removing it can also make the data stationary.

### 5.1 Linear Detrending
**Steps:**
1. **Fit a regression line** on your time series data
2. Take the **trend line values** and **subtract** them from the original time series data
3. The resulting series will be **stationary**

```
Detrended_Value = Original_Time_Series_Value  -  Trend_Line_Value
```

### 5.2 Moving Average Detrending

**First, what is Moving Average?**
- There is a **window size**
- The window **slides one-by-one** over the observed time series values
- For each window position: **sum the values inside the window and divide by the window size**
- It's called "**Moving**" because the window **slides**; "**Average**" because we take the average

**Example with window size = 3 and data 1…7:**
```
Window 1: average of first 3 values
Window 2: slides → average of next 3 values
Window 3: slides → average of next 3 values
... and so on
```

**Detrending:**
```
Detrended_Value = Observed_Value  -  Moving_Average_Value
```
> This also gives you a **stationary dataset**.

---

## 6. Method 4 — Seasonal Adjustment

> **Purpose:** **Removing the seasonal component** (only seasonality, if that's all you want to remove).

**How to do it — via Decomposition:**
- Use **STL Decomposition** or **Classical Decomposition** *(covered in earlier chapters)*
- When you decompose, you get variables where you can store:
  - **Trend**
  - **Seasonality**
  - **Residual**

**Then:**
```
Trend removed      →  Original  -  Trend component        (this is part of detrending)
Seasonality removed →  Original  -  Seasonal component
```

> Since we already **extracted the seasonal component** through decomposition, subtracting it from the observed value **removes seasonality** → your time series data becomes stationary.

---

# 7. Python Implementation

## 7.1 Setup — Stationarity Check Functions

Two helper functions were created:
1. One for the **ADF test**
2. One for the **KPSS test**

> You can use **either test** to check stationarity.
> The only input needed is the **series**. `adfuller` is a **statsmodels** function used to check whether a time series is stationary or not.

---

## 7.2 Baseline: Test the Raw Stock Close Price

```python
# pass prices into the ADF test function
```
| Output | Value | Conclusion |
|---|---|---|
| **p-value** | **Much greater than 0.05** | ➡️ Data is **NON-STATIONARY** |

---

## 7.3 Applying Differencing

```python
# .diff() is a series function — gives first order differencing
prices_diff = prices.diff()
```

**Result observation:**
- The **first value is NaN**
- Second value is **−1.3899** → *Why negative?* Because the value at 185 (current) minus 184-ish... the **past value was larger than the current value** → the difference comes out negative
- Same logic applies for all subsequent values (e.g., 1821 minus the previous value)

**Second order differencing:**
```python
prices_diff.diff()     # difference the already-differenced series
```
→ We get **two NaN values at the start**.

> If you **drop/remove those NaN values**, you effectively have your **first order differencing** result.

---

## 7.4 Applying Transformations

```python
prices_log       = np.log(prices)              # Logarithmic
prices_sqrt      = np.sqrt(prices)             # Power (square root)
prices_boxcox    = stats.boxcox(prices)        # Box-Cox  (requires positive values only!)
```

**Test results:**

| Transformed Series | ADF p-value | Stationary? |
|---|---|---|
| **prices_log** | High | ❌ Not stationary |
| **prices_sqrt** | — | ❌ Not helpful |
| **prices_boxcox** | Quite high | ❌ Not stationary |

### 🎯 Conclusion
> **None of the three transformations worked.**
> **Why?** Because **the variance in our data is not very high** — checking the data again confirms the variance is not excessively high; **the data already has stable variance**. So transformation was of **no help at all**.

---

## 7.5 Applying Differencing Properly — Success ✅

```python
prices_diff_series = prices.diff().dropna()   # dropna() → we cannot feed missing values into the test

# Test:
# if p_value < 0.05  →  True
```
| Check | Result |
|---|---|
| `p_value < 0.05` | **True** |

> ✅ **With the help of differencing, our time series data became STATIONARY.**
> ❌ With the three transformations, it did **not** become stationary.

---

## 7.6 Applying Detrending

### Method A — Linear Detrending
```python
# 1. Find the STARTING and LAST value of the trend
# 2. Use np.polyfit with np.arange for the length of the data

# np.arange(len(prices))  → generates the index range equal to the available data length
# np.polyfit(...)         → fits the polynomial/trend line

trend_line = ...                              # the trend line values
prices_detr = prices - trend_line             # subtract trend from original prices
```

**Result:**
| Check | Result |
|---|---|
| Value | ✅ **Decreased** (trend removed) |
| ADF test | ❌ **Still NOT stationary** |

> 💡 **Tip:** If you have studied **cycle length**, you can also **fit a Linear Regression model** and subtract that fitted trend line from the original price value instead.

**Plot:** The **blue line** is the computed trend line; the other is the complete observed value. Subtracting the trend from the observed value gives the **detrended value**.

### Method B — Moving Average Detrending ✅
```python
window_size = 12                     # you can change this and see how the detrending changes
moving_avg  = prices.rolling(window=window_size).mean()
prices_ma_detr = prices - moving_avg
```

**Result:**
| Check | Result |
|---|---|
| ADF p-value | **Less than 0.05** |

> ✅ **With the help of Moving Average Detrending, our data became STATIONARY.**

**Plot:** The blue line is the **Moving Average of window 12**.

---

## 7.7 Applying Seasonal Adjustment

```python
# Call seasonal_decompose (Classical Decomposition — as covered earlier)
decomposition = seasonal_decompose(prices, model='additive')

# model='additive' → because additive vs multiplicative was explained earlier
# (when to use which — covered in the decomposition chapter)

adjusted_prices = prices / seasonal_component        # remove the seasonal part
```

**Result:**
| Check | Result |
|---|---|
| ADF p-value for `adjusted_prices` | **Less than 0.05** |

> ✅ **The data became stationary after removing the seasonal part.**

---

## 8. 🏁 Chapter 7 Final Summary Table

| Method | Formula / Idea | Applied to Stock Close Price → Stationary? |
|---|---|---|
| **First Order Differencing** | `Yt − Y(t−1)` via `.diff()` | ✅ **YES** |
| **Second Order Differencing** | Difference applied on first-order differences | (used if 1st order isn't enough) |
| **Seasonal Differencing** | Current value − value 12 periods back | (for seasonal data) |
| **Log Transformation** | `np.log(prices)` | ❌ No |
| **Square Root (Power)** | `np.sqrt(prices)` | ❌ No |
| **Box-Cox** | `stats.boxcox()` — needs **all positive values** | ❌ No |
| **Linear Detrending** | Subtract fitted trend/regression line | ❌ No (values decreased but not stationary) |
| **Moving Average Detrending** | Subtract rolling mean (window = 12) | ✅ **YES** |
| **Seasonal Adjustment** | Remove seasonal component from decomposition | ✅ **YES** |

### Key Takeaways
1. **Always test first** (ADF / KPSS) before and after applying a method.
2. **Transformations only help when variance is very high** — if variance is already stable, they won't help.
3. **Box-Cox needs strictly positive data** → this is where **domain knowledge** matters.
4. **Window size in Moving Average detrending is a tunable hyperparameter** — experiment with it.
5. **Decomposition (STL / Classical)** gives you trend and seasonal components, which you can subtract to remove them.

---
---