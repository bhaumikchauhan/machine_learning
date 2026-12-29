# Chapter 2 — Time Series Data
### Summary Notes

---

## 1. What is Time Series Data?

**Definition:**
> Time series data is data that is divided at **different time intervals**.

More formally:
> A time series is **nothing but observations collected over a sequence of time intervals**.

**Simple test:** If your dataset has a column containing a **date** or a **time**, then it is time series data.

**Even simpler rule:**
> Any observation that is **recorded on a time basis** is time series data.

---

## 2. Time Intervals

The "interval" is the unit at which observations are recorded. Common interval types:

| Interval | Example of record count |
|---|---|
| **Yearly** | 1 record per year |
| **Quarterly** | 4 records per year |
| **Monthly** | 12 records per year |
| **Daily** | ~31 records in a month |
| **Hourly** | 24 records in a day |
| **Weekly** | 1 record per week |
| **Minutely / Second-wise / Millisecond-wise** | Used in high-frequency data |

The data is **partitioned based on this interval**, and that's what makes it a time series.

**Example shown:** Apple's **daily stock data** — you get a set of records/features per day, including that day's price values.

---

## 3. Real-Life Examples of Time Series Data

1. **Stock Prices** — fluctuations are recorded and maintained every minute, every second, etc.
2. **Sales Data** — a company tracking how much it sold **daily or yearly** maintains this as a time series.
3. **Weather Data** — used for weather forecasting; **temperature, humidity, rainfall** are all maintained as time series data.
4. **Social Media Activity** *(currently trending)* — time spent on a platform last month, which activities were performed, at what time a post was liked, when a comment was made — all tracked on a time basis.

---

## 4. Characteristics of Time Series Data

### ① Chronological Order
- The data is **separated and recorded at regular intervals**.
- Example: if the data is daily, a **weekly record will not suddenly appear in the middle**.
- The chronological order of time series data must be **fully maintained**.

### ② Sequential Order
- Time data follows a **sequence** — one observation follows another in order.
- **Example:** tomorrow's data will slightly depend on today's data; today's data influences tomorrow's.
- Because of this sequential structure, we are able to observe **trends** and **seasonality**.

### ③ Temporal Components
- Time series data contains components such as:
  - **Trend**
  - **Seasonality**
  - **Cycle** (if any cyclic pattern is present)
  - **Noise** — because every dataset contains noise; a completely perfect time series data is never received.

### ④ Constant Frequency
- The data should be recorded at a **constant frequency** with **no breaks**.
- ⚠️ In practice, **real-world time series data is NOT like this** — breaks/gaps do occur.

### ⑤ Continuous Data without Missing Values
- As an ideal characteristic, the series should be **continuous with no missing values**.
- (In reality this often has to be fixed during preprocessing.)

### ⑥ Dynamic Nature
- Time series data is **not static** — it is influenced by **external factors**.
- **Example (Stocks):** everything happening in the stock market affects stock prices.
- **Example (Temperature):** external **climate factors** affect temperature data.

### ✅ Practical Advice
> Before working on any dataset, **first confirm whether these characteristics match**. If they don't match, you need to make them match **before doing any analysis**.
> Think of these as the **criteria/prerequisites** for proceeding with time series analysis.

---

## 5. What is Time Series Analysis?

> Time series analysis is **nothing but statistics**. All its models are based on a **mathematical/statistical formula**.
>
> It is a **statistical technique used to extract meaningful insights about patterns and trends of the data**.

---

## 6. Main Goals of Time Series Analysis

There are **two main goals**:

### Goal 1 — Understanding the Past Behavior
Analyze the available **past data** (e.g., the data of the last one year) and understand its **trends and patterns**.

### Goal 2 — Forecasting the Future
Once the past trend/pattern is understood, **predict what will happen in the future**.

> Understanding the past is what **enables** forecasting the future.

---

## 7. It's Not Just About Giving a Forecast Number

Beyond forecasting, understanding past behaviour gives you **business insights**.

### E-commerce Example (from the video)
Suppose you work at an e-commerce company and need to report on / plan for a product. By analyzing **past behaviour**, you can answer:

- How should we **target this product this month**?
- Should we **lower the price**?
- Should we apply a **discount**?
- Should we **advertise** it on other platforms?

These questions get answered by looking at:
- **How the product sold** in the past
- **How purchases behaved according to price**
- **How customers responded to discounts**

**Key point:**
> Forecasting is **not** just "apply ARIMA or SARIMA and output a number." You must **understand the past behaviour** and then use it to advise the business — e.g., how to target customers and products in the coming month.

---

## 8. Why Time Series Skills Are Valuable for Your Career

- Time series analysis is a **very important topic for Data Analysts and Data Scientists**.
- **Companies actually work on time series data** — this is the data that is really used in industry.
- If you present a **plain/normal dataset project** in an interview, it creates a **weaker impression**.
- But if you show a project where you **analyzed a company's real time series data and gave recommendations**, it is **far more impactful** — because that is exactly how work happens inside companies.

---

## 9. Visualizing Time Series Data

Tool used in the demo: **Matplotlib**

| Plot Type | When to use |
|---|---|
| **Line Chart** | The most common choice — used for **most time series plots** (e.g., closing price vs. date, where the X-axis is the date). |
| **Candlestick Chart** | Use when working specifically with **stock data** — shows **Open, High, Low, Close** all **in a single plot**. |
| **Multiple Lines** | Used when you need to **compare one series against another** (e.g., multiple lines shown together in one chart). |

**Example demonstrated:** Plotting **Apple's closing price** against **date** using Matplotlib — giving a standard line chart with price on one axis and date on the X-axis.

---

## 10. Quick Revision Table

| Concept | Key Point |
|---|---|
| Time series data | Observations collected over a sequence of time intervals |
| Interval | Yearly, quarterly, monthly, daily, hourly, minutely, second-wise, millisecond-wise |
| 6 Characteristics | Chronological order, Sequential order, Temporal components, Constant frequency, Continuous/no missing values, Dynamic nature |
| Temporal components | Trend, Seasonality, Cycle, Noise |
| Nature of analysis | A **statistical technique** for extracting insights on patterns & trends |
| 2 Main goals | ① Understand past behaviour ② Forecast the future |
| Beyond forecasting | Business decisions — pricing, discounts, advertising, customer targeting |
| Visualization | Line chart (general), Candlestick (stocks: OHLC), Multiple lines (comparison) |