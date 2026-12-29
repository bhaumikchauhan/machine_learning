# Chapter 4 — STL Decomposition using LOESS
### Summary Notes

---

## 1. Recap of Previous Chapter (Classical Decomposition)

Before this chapter, we had covered:
- **Classical Decomposition** — how to perform it
- **Additive vs Multiplicative models** — what they are and how to identify them
- **Components** — Trend, Seasonality, Cyclic nature, Noise/Residual
- Understanding decomposition both **visually (figures)** and **with Python code**

Now we move to the second and more flexible decomposition technique: **STL**.

---

## 2. What is STL Decomposition?

> **STL = Seasonal-Trend decomposition using Loess**

### What is LOESS?
> **LOESS = Locally Estimated Scatterplot Smoothing**

- It is a kind of **smoothing method** that uses **linear regression** to smooth out the time series data.
- Smoothing is applied locally (region-wise) rather than fitting one global line.

### 🎯 Main strength
> LOESS / STL is **very good at handling outliers** in time series data.
> It is used **mostly when the data contains a lot of outliers**.

---

## 3. Why STL? (STL vs Classical Decomposition)

**Comparison setup used in the video:**
- **Left figure:** LK stock price decomposed using **Classical Decomposition**
- **Right figure:** the **exact same data** decomposed using **STL**

### 3.1 Trend
- The **trend is almost similar** in both classical and STL decomposition.
- ✅ No major difference here.

### 3.2 Seasonality ⭐ (the biggest difference)

| | Classical Decomposition | STL Decomposition |
|---|---|---|
| Seasonal pattern | **Fixed** seasonal pattern | Similar pattern, but it **changes over time** |
| Assumption | **Assumes** the data has fixed seasonal patterns | Does **not assume** a fixed pattern |
| What it shows | A repeated, identical-looking pattern | The **actual** seasonal pattern present in the data |

**Observation in the figure:**
- In classical decomposition you see the **same fixed pattern repeating**.
- In STL you also see a **similar pattern**, but the pattern in period 1 → period 2 → period 3 → period 4 are **similar yet not identical** — they evolve over time.

> ✅ **It is better to find the ACTUAL seasonal pattern using STL decomposition**, because seasonal variations change over time in real data.
> ➡️ **STL is better than Classical for seasonal variation.**

### 3.3 Residual
- The residuals also show **some changes** between the two methods.

### 3.4 Outlier Handling ⭐

| Classical Decomposition | STL Decomposition |
|---|---|
| **Easily influenced by outliers** | Uses the **Loess method**, which **can handle outliers** |

**Practical recommendation:**
> If your data **has outliers present and you cannot remove them**, but you still want to decompose it so that **Trend + Seasonality + Residual adds up back to your actual time series** → **use STL decomposition**.

---

## 4. ⚠️ Limitation of STL

> **STL decomposition cannot handle Multiplicative models.**
> It can **only handle the Additive model**.

| | Additive | Multiplicative |
|---|---|---|
| **Classical Decomposition** | ✅ Supported | ✅ Supported |
| **STL Decomposition** | ✅ Supported | ❌ Not supported |

---

## 5. ✅ Simple Decision Rule (Practical Implementation)

When you actually implement decomposition on a dataset, use this simple rule:

```
IF time series data is ADDITIVE-based        →  USE STL Decomposition
IF time series data is MULTIPLICATIVE-based  →  USE Classical Decomposition
```

> Keep this simple rule in mind, **decompose your time series data, and then analyze it**.

---

## 6. Python Implementation of STL

### 6.1 Library
- The **statsmodels** library gives us the **STL** function.
- **STL** here stands for the STL decomposition method.

### 6.2 Parameters

| Parameter | Notes |
|---|---|
| **Series / data** | The time series column you want to decompose (same as classical) |
| **period** | Kept the same as before → **30 days** |
| ~~**model**~~ | ❌ **NOT available in STL** — because classical had an extra `model` parameter where you pass `'additive'` or `'multiplicative'`. **STL only supports additive**, so this parameter doesn't exist here. |

### 6.3 Workflow
```python
from statsmodels.tsa.seasonal import STL

stl = STL(stock_data['Close'], period=30)   # no 'model' parameter needed
result = stl.fit()                          # fit the decomposition
```
1. Create the STL object, passing the **series** and the **period** (30 days)
2. **Fit** the model
3. **Store** the result in a variable (e.g., `result`)
4. **Plot** the components in the **same way as classical decomposition** — i.e., access `trend`, `seasonal`, and `resid`

### 6.4 Output Figure
Running the code gives you the **same 4-panel figure** as seen earlier:

| Panel | Description |
|---|---|
| **Original** | The original time series data |
| **Trend** | The long-run direction |
| **Seasonal** | The seasonal component (actual, time-varying) |
| **Residual** | Random fluctuation left over |

---

## 7. Quick Revision Table

| Concept | Key Point |
|---|---|
| **STL** | Seasonal-Trend decomposition using **Loess** |
| **LOESS** | **Locally Estimated Scatterplot Smoothing** — smoothing method using **linear regression** |
| **Best for** | Data with **many outliers** |
| **Trend** | Almost identical in Classical and STL |
| **Seasonality** | Classical = **fixed** pattern; STL = **actual, changing over time** |
| **Outliers** | Classical = easily influenced; STL = **can handle** |
| **Limitation of STL** | **Only additive** — cannot handle multiplicative |
| **Classical** | Supports **both** additive and multiplicative |
| **Rule** | Additive data → **STL**; Multiplicative data → **Classical** |
| **Code difference** | STL has **no `model` parameter**; period stays the same (30 days); then `.fit()` and plot trend/seasonal/resid |

---
---