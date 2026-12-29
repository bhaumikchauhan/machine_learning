# Chapter 3 — Time Series Decomposition
### Summary Notes

---

## 1. Why Decompose a Time Series?

A time series is made up of several **parts / temporal components**. Decomposition means **breaking the series into these components** so that we can properly **understand its behaviour**.

Instead of looking at one raw series, we separate it into:

1. **Trend**
2. **Seasonality**
3. **Cyclic Nature**
4. **Residual** (also called **Noise**)

**Demonstration data used:** LK (Larsen & Toubro) stock price — a normal-looking time series that we then split into its individual components to check what trend, seasonality, cyclic behaviour, and noise exist inside it.

---

## 2. Component ① — Trend

> **Definition:** Trend is the **long-term direction** of the data.

Two directions are possible:

| Trend Type | Meaning | Example |
|---|---|---|
| **Upward Trend** | Data is moving **up** — increasing order | Stock price / sales are rising |
| **Downward Trend** | Data is moving **down** — decreasing order | A company's sales have been decreasing over the past few months |

**Important points:**
- A trend is **not always a single straight line** — it is the general long-run direction, not a perfect line.
- Increasing order → **upward trend**; Decreasing order → **downward trend**.
- By simply **looking at** any time series, you can usually say whether its trend is upward or downward.

**Example observed in the LK stock plot:**
- **Mid-January → Mid-April:** prices were **decreasing** → **downward trend**
- **Mid-April → Mid-July:** prices were **increasing** → **upward trend**

---

## 3. Component ② — Seasonality

> **Definition:** A **repeating pattern** in the time series data at **fixed / regular intervals** (e.g., certain months, certain seasons).

**How to identify it:**
- Look for a pattern that appears **again and again at a fixed interval**.
- In the LK stock example, the pattern appeared **at the start of every month** — the value would **increase, fluctuate a little, then decrease**, and then the same thing would repeat at the next month's start.
- ⚠️ The repeating patterns will **never be exactly identical** because it is **real-world data** — you will see **similar** patterns, not identical ones.

**Key phrase:**
> **Repeating pattern at fixed intervals = Seasonality**

---

## 4. Component ③ — Cyclic Nature (⚠️ NOT the same as Seasonality)

This is a point where **many people get confused** — they treat seasonality as cyclic, but they are different.

| | Seasonality | Cyclic |
|---|---|---|
| Pattern | Repeating | Similar pattern repeats |
| Interval | **Fixed / regular interval** | **NOT a fixed interval** |
| Time span | Within a fixed cycle (e.g., every month, every year) | Can occur **anytime over the span of years** |
| Frequency | Repeats many times inside one year | May appear after **2 years, 3 years**, etc. |

- In cyclic behaviour, you do **not** see the same pattern repeatedly within a single year.
- Instead, something similar may show up **after two years or three years**.
- **Example:** something happens in a company, and after 2–3 years, a similar pattern appears again in the time series → that's the **cyclic nature**.

### Two types of Cycles
1. **Economic Cycle** — caused by factors in the economy
2. **Business Cycle** — caused by factors in the business/industry

> Certain factors influence the series, and after **a year or two years**, a similar pattern appears again in the time series data.

---

## 5. Component ④ — Residual / Noise

> **Definition:** **Sudden fluctuation** in the time series data — the random variation that is **separate from trend, seasonality, and cyclic** components.

- These are the **sudden spikes / drops** left over after removing the other three components.
- Whatever fluctuation and data points **remain**, that is your **noise**.

**Example:** For stock prices, if some **news comes out**, the stock price may **suddenly decrease or increase** the next day. Such sudden spikes are noise — they don't belong to trend, seasonality, or cyclic nature.

---

## 6. Understanding Decomposition with a Quarterly Figure

A figure was used showing **quarterly data across several years** (Q1, Q2, Q3, Q4 repeated over multiple years), with the actual **values** of the time series plotted over the quarterly periods.

**What we observe:**

| Observation | Interpretation |
|---|---|
| The series moves **increasingly upward** | **Trend** = upward trend |
| Every year there is a **spike** between **2nd and 3rd quarter** — value rises sharply then falls back | **Seasonality** |
| Scattered points that **differ a lot from the normal data** | **Noise / noising** |

**Simple real-world seasonal example:**
> **Air conditioner sales** — sales increase **every year in summer**. That recurring, fixed-period rise is seasonality (here, appearing between Q2 and Q3).

### Anomaly Detection as a Use Case
- In real-world scenarios, we often also apply **anomaly detection** on time series data.
- The idea: **capture the values that come out differently from normal behaviour**, and even **forecast when such anomalies may occur**.
> 🎯 *"That is the best use case of time series analysis"* — if you can detect anomalies in a dataset and predict when the next one may come, you can build something very valuable.

---

## 7. Types of Decomposition

There are **two types of decomposition models**:

1. **Additive**
2. **Multiplicative**

### The Core Idea
A time series is **formed by combining all its components**. So if you decompose it and then **re-combine** them, you should get back the **original time series data**.

The question is: **do we combine them by ADDING, or by MULTIPLYING?**

### Formulas

**Additive Model:**
```
Original(t) = Trend(t) + Seasonal(t) + Residual(t)
```
> If **adding** all the components gives you back the original time series → use the **Additive model**.

**Multiplicative Model:**
```
Original(t) = Trend(t) × Seasonal(t) × Residual(t)
```
> If the overall behaviour of the series is **increasing over time**, and **multiplying** the trend, seasonality, and residual gives back the original data → use the **Multiplicative model**.

---

### 7.1 When to Use Which? (Relationship Type)

Before decomposing, you must first **understand the nature of the data** — whether additive decomposition will work better, or whether it has a multiplicative nature.

| | **Additive Relationship** | **Multiplicative Relationship** |
|---|---|---|
| Seasonal variation | **Constant** across the series | **Proportional to the level of the trend** |
| Visual test | If you draw lines through the **upward spikes** and **downward spikes**, they run **parallel** — the distance between them is **equal/similar** throughout | As the trend moves up, the seasonal swings **also widen**; the seasonal variation **grows** with the trend level |
| Behaviour | Trend increases, but seasonal fluctuation stays the **same** | Trend increases **and** seasonal variation increases along with it |

**Decision rule:**
- Seasonal variation **grows/decays with the level of the series** → **Multiplicative**
- Seasonal variation stays **roughly the same size** regardless of level → **Additive**

### 7.2 Which one for the LK Stock Data?
> For the LK stock prices we plotted, check both the **downward trend region** and the **upward trend region** — the **variation stays similar** in both; it is **not multiplying**.
> ✅ Therefore, for this data, **decomposing with the Additive model gives the best results.**

---

## 8. Practical Implementation (Python)

### 8.1 Imports & Data Download
```python
import yfinance as yf          # 'yf' — finance library for downloading stock data
import matplotlib.pyplot as plt  # for visualization
import warnings
warnings.filterwarnings("ignore")  # so no warnings appear
```

**Downloading the stock data:**
- Pass the ticker symbol (e.g., `"LK"`) to `yf.download()`
- Parameters available: **`start`** and **`end`** — to fetch data only between a particular time range (e.g., if you need data only till May)
- The function returns a **DataFrame**
- Print `"Download complete"` after download
- The data starts from **2nd January** and contains **Open, High, Low, Close** for **every day**

### 8.2 Plotting the Original Series
```python
plt.plot(stock_data.index, stock_data['Close'])   # date on X-axis, Close price on Y-axis
plt.xlabel("Date")
plt.ylabel("Price")
plt.title("Close Price")
plt.legend()      # to place the legend
plt.grid()        # grid lines on both x-axis and y-axis
plt.show()
```
**Key points:**
- The **date is present in the DataFrame's index**
- The **Close** feature/column is available as the price
- Labels, title, legend, and grid are added for a clean, readable chart

### 8.3 Performing Classical Decomposition
```python
from statsmodels.tsa.seasonal import seasonal_decompose

decomposition = seasonal_decompose(stock_data['Close'], model='additive')
```
- The decomposition is done using the **statsmodels** library
- `seasonal_decompose` provides **three components**: **Trend, Seasonal, and Residual**
- `model='additive'` is passed — because we concluded this series is **additive**
- The returned function elements are stored in the variable `decomposition`
- Finally, the components are **plotted**

### 8.4 Interpreting the 4-Panel Decomposition Figure

The plot shows 4 subplots: **Original → Trend → Seasonal → Residual**

| Panel | What it shows |
|---|---|
| **Original** | The actual original time series data (the raw close price plot) — kept for **comparison** |
| **Trend** | Shows the series going **downward** and then **upward** — matching what we visually observed in the original plot |
| **Seasonal** | The patterns visible here are **quite similar to each other** across cycles — confirming repeating seasonal behaviour |
| **Residual** | **Nothing but the random fluctuation** of the data |

**How to validate:** Compare the **Original** subplot with the three component subplots. The values at any given time in the residual represent purely the **random fluctuation** left over after trend and seasonality are removed.

---

## 9. Quick Revision Table

| Concept | Key Point |
|---|---|
| **Decomposition** | Splitting a time series into its temporal components to understand behaviour |
| **4 Components** | Trend, Seasonality, Cyclic, Residual (Noise) |
| **Trend** | Long-term direction — **upward** (increasing) or **downward** (decreasing); not always a straight line |
| **Seasonality** | Repeating pattern at **fixed intervals**; similar but not identical in real data |
| **Cyclic** | Similar pattern but **NOT at fixed intervals**; can appear after 2–3 years |
| **Cycle types** | **Economic cycle**, **Business cycle** |
| **Residual/Noise** | Sudden fluctuations/spikes; random variation unexplained by other 3 components |
| **Seasonal vs Cyclic** | ⚠️ Most common confusion — seasonality = fixed interval; cyclic = no fixed interval |
| **Additive model** | `Y = T + S + R` → seasonal variation is **constant** (spike lines are parallel) |
| **Multiplicative model** | `Y = T × S × R` → seasonal variation is **proportional to trend level** |
| **Choosing model** | Inspect the plot: constant amplitude → additive; growing/shrinking amplitude → multiplicative |
| **Anomaly detection** | Highlighted as the **best use case** — detect abnormal values & forecast when they may occur |
| **Libraries** | `yfinance` (download stock data), `matplotlib` (plotting), `statsmodels.tsa.seasonal.seasonal_decompose` (decomposition) |
| **This chapter's decomposition type** | **Classical Decomposition** (additive) |