# Chapter 6 — Stationarity Tests: ADF | KPSS | KS Test
### Summary Notes

---

## 1. Overview

In the previous video we learned **weak vs strict stationarity**, their difference, and their use cases.
In this video we learn the **tests** used to check whether a time series is stationary or not.

**Three tests are covered:**

| Test | Full Form | Checks |
|---|---|---|
| **ADF Test** | Augmented Dickey-Fuller | **Weak** stationarity (unit root present?) |
| **KPSS Test** | Kwiatkowski-Phillips-Schmidt-Shin | **Weak** stationarity (residual variance) |
| **KS Test** | Kolmogorov-Smirnov | **Strict** stationarity (distribution equality) |

---

# PART A — Testing WEAK STATIONARITY

Two tests are used for weak stationarity: **ADF** and **KPSS**.

---

## 2. ADF Test (Augmented Dickey-Fuller)

### What it does
> The ADF test checks whether a **unit root is present** in the time series data.

> **Unit Root = a Non-Stationary Trend**

So ADF only checks: *is there a unit root in your time series data, or not?*

### Hypotheses
*(Same structure as hypothesis testing in statistics)*

| Hypothesis | Statement | Meaning |
|---|---|---|
| **H₀ (Null)** | Data **has a unit root** | Data is **Non-Stationary** |
| **H₁ (Alternative)** | Data has **no unit root** (no non-stationary trend present) | Data is **Stationary** |

### Decision Criteria (TWO ways)

**① p-value method**
```
If p-value < 0.05  →  Data is STATIONARY
   (strong evidence AGAINST H₀ → we accept H₁ → stationary)

If p-value > 0.05  →  Data is NON-STATIONARY
```

**② Statistic vs Critical Value method**
```
Python gives you:  p-value, ADF statistic, and Critical Values

If ADF statistic  <  Critical value  →  REJECT H₀  →  Data is Stationary
If ADF statistic  >  Critical value  →  Data is Non-Stationary
```

---

## 3. KPSS Test

### Working
> The KPSS test **fits a constant-mean model (regression) on the data** and **measures the variance of the cumulative sum of the residuals**.

**Step-by-step:**
1. You have the **residuals** (residual = component already understood from decomposition)
2. Take the **cumulative sum** of the residuals → this produces a graph that keeps accumulating
3. On that cumulative sum, **fit the constant mean model**
4. **Test** whether the p-value is less than the significance value

### Hypotheses
| Hypothesis | Statement |
|---|---|
| **H₀ (Null)** | Data is **Stationary** |
| **H₁ (Alternative)** | Data is **Non-Stationary** |

> ⚠️ Note: KPSS is the **opposite** of ADF in terms of how the hypotheses are set up.

### Decision Criteria
```
If p-value < 0.05                       →  Data is NON-STATIONARY
If KPSS statistic > Critical value      →  Data is NON-STATIONARY
```

### Regression Parameter (important in code)
| Parameter | Use |
|---|---|
| **`c`** | Constant level stationarity |
| **`ct`** | Trend stationarity (use this to check for trend) |

> 🔎 If you want to go **deep** into how ADF and KPSS work internally, you can research further. But **for checking stationarity in time series analysis**, you only need to know *exactly what they do*:
> - **ADF** → checks for presence of a **unit root (non-stationary trend)**
> - **KPSS** → fits a **mean model**, calculates, and measures the **variance of the cumulative sum of residuals**

---

## 4. Why do we need TWO tests for weak stationarity?

> So that you can **double-check** whether your data is really stationary.

| Test | What it is doing |
|---|---|
| **ADF** | Checking whether a **non-stationary trend / unit root** is present |
| **KPSS** | Computing the **variance of the residuals** |

> ✅ If **both tests give the same result** that the data is stationary → then the data is **completely stationary**.

---

# PART B — Testing STRICT STATIONARITY

## 5. KS Test (Kolmogorov-Smirnov)

### Logic
> **If the data is strictly stationary, it will also be weakly stationary** — because the **properties of weak stationarity are also present in strict stationarity**.
> So, **after checking weak stationarity, you can check strict stationarity using the KS test.**

### What it does
> The KS test compares the **empirical distribution** (Cumulative Distribution Function) of samples.

**How:**
- Take **one time series sample**
- Take **a part** of it and **another part** of it (two samples)
- **Compare the CDFs** of both samples → check whether they are **equal or not**

**Example comparisons:**
- Compare **Part 1 vs Part 2**
- Or **Part 2 vs Part 3**
- Or **Part 1 vs Part 3**
→ In all cases, ask: *is the distribution of both samples the same, or not?*

### Decision Criteria
```
If p-value > 0.05  →  There is NO difference in distributions
                      ➡️ Data is COMPLETELY STRICTLY STATIONARY

If p-value < 0.05  →  Distributions differ
                      ➡️ Only WEAKLY stationary (not strict)
```

### Illustration from the video
- **Weakly stationary series:** if you take Sample 1 and Sample 2 → their distributions **slightly change** (one distribution extends up to one range, the other up to a different range) → there **is** a difference.
- **Strictly stationary series:** if you compare **any** parts (Part 1 vs Part 2, Part 2 vs Part 3, Part 1 vs Part 3) → **all three come out with the same distribution**.

---

# PART C — Python Implementation

---

## 6. ADF Test in Python

```python
from statsmodels.tsa.stattools import adfuller

result = adfuller(stock_data['Close'])   # pass the time series as the parameter
```

- The **statsmodels** library provides the `adfuller` function
- Pass your **stock data / time series** (here, the `Close` price) as the parameter
- The result is stored in a variable (e.g., `adf`)

**Then print:**
- **ADF statistic**
- **p-value**
- **Critical values**

### Result interpretation (demo on stock close price)
| Output | Value | Conclusion |
|---|---|---|
| **ADF statistic** | **Greater than** the critical value | → Data is **Non-Stationary** |
| **p-value** | **0.8** (far greater than 0.05) | → **Strong evidence** that the data is **Non-Stationary** |

✅ Both decision criteria agree → **stock price data is non-stationary**.

---

## 7. KPSS Test in Python

```python
from statsmodels.tsa.stattools import kpss

result = kpss(stock_data['Close'], regression='ct')
```

- Import the `kpss` function from statsmodels
- Pass the **stock close price**
- Pass the **regression** parameter:
  - **`'c'`** → constant level stationarity
  - **`'ct'`** → trend (used here to check for trend)
- Simply print the test results for better understanding

### Result interpretation (demo)
| Output | Value | Conclusion |
|---|---|---|
| **KPSS statistic** | Largest among the critical values (e.g., statistic ≈ 0.3 vs critical values 0.1, 0.1, 0.2) | **Statistic > Critical value** → **Non-Stationary** |
| **p-value** | **Less than 0.05** | → **Non-Stationary** |

### ✅ Final Conclusion from ADF + KPSS
> **Both tests follow the same decision criteria and both indicate the same result → our data is a COMPLETELY NON-STATIONARY dataset.**

---

## 8. KS Test in Python (Synthetic Data)

Since real time series data may not be handy for demonstration, **synthetic data** was generated. (You can also apply this on real time series data.)

### Setup
```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp     # the KS two-sample test
```
- Generate synthetic data for **500 values**
- **`np.random.seed(0)`** → so that **every time you run it, the same values are generated** (reproducibility)
- **Strictly stationary data** → generated using **normally distributed random noise**
  - *(If the distribution is normal, that data stays completely strictly stationary)*
- **Weakly stationary data** → **some variance was introduced** to it

### The Function
```python
def ks_test_stationarity(series):
    # split the series into two halves
    first_half  = series[:len(series)//2]   # 250 values
    second_half = series[len(series)//2:]   # 250 values

    stat, p_value = ks_2samp(first_half, second_half)
    return stat, p_value
```

**What the function does:**
1. Takes the series as input
2. **Splits the series by 2** → two series of **250 values each**
3. Runs `ks_2samp` on the two halves
4. **Calculates and returns the statistic and the p-value**

*(Note: normally these two halves come from the same time series — here it's synthetic data, but the logic is the same.)*

### Calling the function
```python
# Test 1: Strictly stationary series (normal noise)
stat_strict, p_strict = ks_test_stationarity(strict_stationary_series)

# Test 2: Weakly stationary series (variance introduced)
stat_weak, p_weak = ks_test_stationarity(weak_stationary_series)

# Then plot the figures
```

### Results
| Series | p-value | Decision |
|---|---|---|
| **Strictly stationary** | **0.6** (high p-value, > 0.05) | **No difference in distribution** — whether you take the first half, the second half, or any part → the distributions are the same. Split in the middle, both halves' distributions are identical → ✅ **Complete Strict Stationary data** |
| **Weakly stationary** | **Less than 0.05** | Distributions **differ** → it is **Weakly stationary**, not strictly stationary. You can also verify visually that the distributions of the two parts differ. |

---

## 9. Master Summary of All 3 Tests

| | **ADF Test** | **KPSS Test** | **KS Test** |
|---|---|---|---|
| **Tests** | Weak stationarity | Weak stationarity | Strict stationarity |
| **Checks** | Presence of **unit root** (= non-stationary trend) | **Variance of cumulative sum of residuals** after fitting a mean model | **Equality of empirical distributions (CDFs)** of two samples |
| **H₀ (Null)** | Data **has a unit root** (non-stationary) | Data is **stationary** | Distributions are **equal** |
| **H₁ (Alt)** | Data has **no unit root** (stationary) | Data is **non-stationary** | Distributions **differ** |
| **Stationary if…** | p-value **< 0.05** OR stat **<** critical value | p-value **> 0.05** AND stat **<** critical value | p-value **> 0.05** |
| **Non-stationary if…** | p-value **> 0.05** OR stat **>** critical value | p-value **< 0.05** OR stat **>** critical value | p-value **< 0.05** |
| **Library function** | `statsmodels.tsa.stattools.adfuller` | `statsmodels.tsa.stattools.kpss` | `scipy.stats.ks_2samp` |
| **Extra parameter** | — | `regression='c'` or `'ct'` | — |

---

## 10. 🎯 Complete Workflow

```
STEP 1 → Run ADF Test        (check for unit root)
STEP 2 → Run KPSS Test       (check residual cumulative variance)
         ↳ If BOTH say stationary → data is COMPLETELY stationary
         ↳ Demo result: ADF stat > critical & p=0.8 | KPSS stat > critical & p<0.05
           ⇒ Stock close price = NON-STATIONARY

STEP 3 → If weak-stationary, run KS Test
         ↳ Split series into two halves → compare distributions
         ↳ p > 0.05 → Strictly stationary
         ↳ p < 0.05 → Only weakly stationary

RESULT → You now know:
         • Is your data stationary or not?
         • If stationary — is it ONLY weak, or weak + strict?

NEXT → Make the non-stationary data stationary
       (Differencing, Transformation, Detrending, Seasonality removal)
```