# Chapter 9 — Forecasting Models
### AR | MA | ARMA | ARIMA | SARIMA
### Summary Notes

---

## 1. ⚠️ Prerequisites (Must Know Before Running Forecasting Models)

Before running forecasting models, you **must** understand:

| Concept | Why it matters |
|---|---|
| **White Noise** | Used as the error term inside the models |
| **Random Walk** | Determines whether your series can be predicted at all |
| **Stationarity** | ⭐ **ALL these forecasting models ASSUME that your time series data is STATIONARY** |

> **You must read the stationarity concept completely and clearly.**

---

## 2. Univariate vs Multivariate Models

The **9 models** covered in this series are split into two categories:

### 🔹 UNIVARIATE Models (Single Variable)
- **AR** (AutoRegressive)
- **MA** (Moving Average)
- **ARMA**
- **ARIMA**
- **SARIMA**

> **Univariate = Single Variable.**
> Use these when you want to predict **that same time series only** and **you have no other information**.
> In these models, **no other time series data has any effect**.

### 🔹 MULTIVARIATE Models (More Than One Variable) — Vector Models
- **Vector Autoregressive (VAR)**
- **Vector Moving Average (VMA)**
- **Vector ARIMA (VARIMA)**

> **Multivariate = more than one variable.**
> These are **multivariate models in which OTHER FACTORS / OTHER TIME SERIES DATA also have an influence.**

---

## 3. Model ① — AR (AutoRegressive)

### Background: What is Regression?
In **Linear Regression**, you have data plotted on the X and Y axes, and you **fit a linear line** through it.

### What makes it "Auto"-regressive?
> In AutoRegressive, the **regression we fit is on the SAME series** — we compute the **linear combination from its own PAST VALUES**.

> **It uses PAST VALUES of its own time series to predict the future.**
> Example: take the data of two-three days ago, and based on that predict **what today's data will be**.

### Order of the AR Model
- Denoted by **p**
- **p = the NUMBER OF LAG OBSERVATIONS** (lagged observations)
- Whatever **p** value you decide → **that many past values** will be used to predict the future

```
p = 1  →  AR model of order 1
p = 2  →  AR model of order 2
```

### ⭐ Important Note on Order
> **Every forecasting model we study has an ORDER that we must set.**
> **The better/correct the order of your model → the better the future prediction**, and **the predicted values will be much closer to the actual values**.

### AR(p) Formula
```
Yt  =  c  +  φ1·Y(t-1)  +  φ2·Y(t-2)  + ...  +  φp·Y(t-p)  +  εt
```

| Symbol | Meaning |
|---|---|
| **Yt** | Current/future value to predict |
| **c** | **Constant term** |
| **φ (phi)** | The **parameters** (φ1, φ2, … φp) |
| **Y(t-1) … Y(t-p)** | The **past values** |
| **εt (error term)** | Nothing but **WHITE NOISE** |

### AR(2) Example
```
Yt = c + φ1·Y(t-1) + φ2·Y(t-2)
```
> Here **φ is a DIFFERENT parameter for each different lag version** (φ1 ≠ φ2).

---

## 4. Model ② — MA (Moving Average)

> **The MA model uses the PAST ERROR TERMS.**
> (Recall: **residuals** were discussed in Time Series Decomposition — Trend, Seasonality, and the **Residual** that is left.)

> The **Moving Average model tells us what value will be in the future using past error terms.**

**Key insight:**
> Just like the AutoRegressive model is a **regression-like model using past values**, the **Moving Average is also a regression-like model — but instead of past values, it uses PAST ERROR TERMS.**

### Order of the MA Model
- Denoted by **q**
- **q = NUMBER OF LAGGED ERROR TERMS** (how many past error terms to use for predicting the future)

### MA(q) Formula
```
Yt  =  εt  +  θ1·e(t-1)  +  θ2·e(t-2)  +  ...  +  θq·e(t-q)
```

| Symbol | Meaning |
|---|---|
| **εt** | **White noise** |
| **θ (theta)** | Parameters (θ1, θ2, … θq) |
| **e(t-1) … e(t-q)** | **Lagged versions of past error terms** |

### MA(2) Worked Example
Assumed parameter values: **θ1 = 0.6**, **θ2 = 0.03**

**Initial values:**
> The **initial values of the error term are kept as ZERO**, because the **window is 2** — the first two values at the start will always be zero.
> *(Similarly, if it were MA of order 3, the starting three error terms would be zero.)*

**How error terms are computed:**
```
Error_Term  =  Actual_Value  -  Forecasted_Value
```

**Step-by-step from the demo:**
| Step | Calculation | Result |
|---|---|---|
| 1st forecast | Forecast = 0 (initial) | **Actual − 0 = 13** → past error term = **13** |
| 2nd forecast | 13 was subtracted from 15 | **7.2** becomes the latest error term |
| Next | Previous error term used = **13** | Latest error term used = the newest one |

> **This is how forecasting is calculated using the error terms.**

### ⚠️ IMPORTANT: Moving Average **Model** ≠ Moving Average **Smoothing Technique**

> You might think — *"But I read about Moving Average differently! Where did error terms come from?"*
>
> There are **TWO completely different types of "Moving Average"**:

| | **① Moving Average FORECASTING MODEL** | **② Moving Average SMOOTHING TECHNIQUE** |
|---|---|---|
| **What it does** | Uses **past error terms** to **predict future values** | Takes a **sliding window** and averages the values inside it to **smooth out high fluctuations** |
| **Types** | MA(q) | **Simple MA**, **Weighted MA**, **Exponential MA** |
| **Example** | — | SMA of window 5 → produces a smoothed line; **this is NOT predicting anything, it's only smoothing out high fluctuation** |
| **Verdict** | ✅ The one used in MA/ARMA/ARIMA models | ❌ **NOT the same as the MA forecasting model** |

---

## 5. Model ③ — ARMA (AutoRegressive Moving Average)

> **ARMA = Combination of the AR model + the MA model.**

**Logic:**
> Suppose you have data whose **current value depends on its past values** (→ needs AR), **but at the same time it also has high fluctuations** (→ needs MA).
> Then you can use the **ARMA model**, which **combines both features** of the AR model and the MA model.

> ✅ **It captures BOTH temporal dependency AND error terms.**

### Order of the ARMA Model
```
ARMA(p, q)
   p  →  Order of the AR model
   q  →  Order of the MA model
```
> Combine both orders to form the ARMA model.

### ARMA(p, q) Formula
```
Yt = c  +  φ1·Y(t-1) + ... + φp·Y(t-p)  +  θ1·e(t-1) + ... + θq·e(t-q)
```

---

## 6. Model ④ — ARIMA (AutoRegressive Integrated Moving Average)

> **ARIMA is ARMA + an extra "I".**

### What does "I" stand for?
> **I stands for INTEGRATED.**
> This "I" part **involves DIFFERENCING** — i.e., the **differencing order**.

### Why Differencing?
> If you have **non-stationary data**, you can use **differencing** to make it stationary.
> **Differencing removes the TREND and SEASONALITY** and makes the data stationary.

### Differencing Orders
| Order | Use |
|---|---|
| **1st order** | One differencing |
| **2nd order** | Two differencings |
| **Max = 3** | **You can go up to 3rd order differencing** |

> ⚠️ **Over-differencing:** If you difference more than that, **all the meaningful information in your values will be LOST.** So **we do not over-difference**.

### Order of the ARIMA Model
```
ARIMA(p, d, q)

p  →  Order for the AR model
d  →  Differencing ORDER  (1 if you did one differencing, 2 if you did two)
q  →  Order for the MA model
```

### Example — ARIMA(1, 1, 1)
| Component | Value |
|---|---|
| **Differencing** | **1** → first order differencing used |
| **AR** | **1** past value (p = 1) |
| **MA** | **1** past error term (q = 1) |

### ARIMA Formula
> In ARIMA, we work on the **DIFFERENCED SERIES** — the difference value of whatever differencing order you set, and on the basis of that value the forecast is produced.

```
∇Yt = φ1·∇Y(t-1) + ... + φp·∇Y(t-p)  +  θ1·e(t-1) + θ2·e(t-2) + ... + θq·e(t-q)
```

---

## 7. Model ⑤ — SARIMA (Seasonal ARIMA)

> **SARIMA = the EXTENDED VERSION of the ARIMA model.**
> Here you still get the **ARIMA model part**, plus an added **S**.
> **S stands for SEASONALITY.**

### When to Use SARIMA
> If your data has **SEASONALITY also present** → then we apply the **SARIMA model**.

### SARIMA Notation
```
SARIMA (p, d, q) (P, D, Q) m
         └──┬──┘ └──┬──┘  └┬┘
            │       │      └── PERIOD (m)
            │       └───────── ORDER of the SEASONAL part
            └───────────────── ORDER of the ARIMA model
```

| Symbol | Meaning |
|---|---|
| **(p, d, q)** | The order of the **complete/non-seasonal ARIMA model** |
| **(P, D, Q)** | The order of the **seasonal part** |
| **m** | The **PERIOD** of the data |

### How to Determine Each Part

**① (p, d, q) — for the COMPLETE series**
> Example:
> - **p = 2** → how many lagged past values it depends on
> - **d = 1** → data is non-stationary, so one differencing
> - **q = 1** → one error term
>
> ➡️ This is for the **complete series**.

**② (P, D, Q) — for the SEASONAL part**
> Take a **single season** and find out what the **P, D, Q values** would be for that **single season** → **that becomes the order of your seasonal part.**

**③ m — the PERIOD**
> Depends on **the nature of your data** — over how many time sequences your data is taken:

| Nature of data / Season cycle | **m** value |
|---|---|
| **Quarterly seasons** (3 months) | **m = 3** |
| **12 months / yearly seasonal cycle** | **m = 12** |
| Daily / Monthly / Yearly — depends | Set accordingly |

> It depends on the **nature of the data** and the **period of the data** — i.e., over how many time sequences you have calculated the data.
> Example: if you have data spanning 3 years and it is a yearly seasonal cycle → **m = 12**.

---

## 8. 🎯 Model Selection Guide (Quick Cheat Sheet)

| If your data… | Use this model |
|---|---|
| Is **past-value dependent** | **AR** |
| Is **fluctuating** (high fluctuation) | **MA** |
| Is **past-value dependent + has high fluctuation** | **ARMA** |
| You **performed differencing** (non-stationary) | **ARIMA** |
| Has **seasonality also present** | **SARIMA** |
| Needs **more than one variable / other series influence** | **VAR / VMA / VARIMA** |

---

## 9. Master Formula Comparison Table

| Model | Formula | Order | Uses |
|---|---|---|---|
| **AR** | `Yt = c + φ1Y(t−1) + … + φpY(t−p) + εt` | **p** | **Past values** of the same series |
| **MA** | `Yt = εt + θ1e(t−1) + … + θq e(t−q)` | **q** | **Past error terms** |
| **ARMA** | `Yt = c + φ1Y(t−1)+…+φpY(t−p) + θ1e(t−1)+…+θq e(t−q)` | **(p, q)** | **Past values + past errors** |
| **ARIMA** | Same as ARMA but on the **differenced series** `∇Yt` | **(p, d, q)** | Past values + past errors + **differencing** |
| **SARIMA** | ARIMA + seasonal AR + seasonal MA terms | **(p,d,q)(P,D,Q)ₘ** | ARIMA + **seasonality** with period **m** |

---

## 10. Key Takeaways

1. **Stationarity is non-negotiable** — all forecasting models **assume** stationary data.
2. **Order selection is the single most important practical skill** — a correct order ⇒ forecasts much closer to actual values.
3. **AR = past values, MA = past errors** — everything else is a combination of these two.
4. **Don't confuse the MA forecasting model with the MA smoothing technique** (SMA/WMA/EMA).
5. **Don't over-difference** — max 3 orders, beyond that you lose meaningful information.
6. **SARIMA's `m`** is dictated by the **nature/period of your data** (3 for quarterly, 12 for yearly/monthly-seasonal, etc.).
7. **Univariate vs Multivariate** — use AR/MA/ARMA/ARIMA/SARIMA for a single series; use VAR/VMA/VARIMA when other series influence the target.