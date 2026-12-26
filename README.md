# AstraZeneca UM Datathon 2025: Cash Flow Intelligence

## 🏆 Project Overview

This repository contains the winning solution for the **Cash Flow Challenge**. We developed an end-to-end pipeline to clean heavily corrupted financial data, forecast weekly liquidity positions, and pinpoint structural anomalies driving risk.

**Key Objective:** Provide Finance teams with reliable visibility into net cash positions and "red flag" irregular transactions for immediate triage.

The competition dataset isn't included in this repository.

## 🚀 Key Insights & Recommendations

* **Liquidity Risk Driver:** **Entity KR10 (Korea)** is the primary source of outflow volatility, with recurring **$3M+ quarterly spikes** (Netting AP) that deviate >2σ from the trend.
* **Inflow Volatility:** **Entity TW10 (Taiwan)** drives AR unpredictability with irregular bulk receipts (~$2.8M).
* **Actionable Advice:** Recommended shifting from "Just-in-Time" funding to a **Buffer-Based Model** holding a **$5.2M reserve** (1σ of forecast error) to mitigate weekly variance.

## 🛠️ Technical Approach

### 1. Data Forensics & Cleaning

The raw dataset contained intentional defects. We engineered a robust cleaning pipeline:

* **Text Recovery:** Systematically fixed **Mojibake (corrupted encoding)** to restore readable Korean text (e.g., recovering "Corporate Tax" labels).
* **Sanitization:** Removed hidden Unicode characters (U+3000 full-width spaces) and standardized uneven decimal precision.
* **Logic Enforcement:** Corrected exchange rate math errors where `Amount USD` $\neq$ `Local` / `Rate`.

### 2. Time-Series Forecasting

* **Algorithm:** **Holt-Winters Exponential Smoothing** (Additive Trend & Seasonality).
* **Why Holt-Winters?** It explicitly models the monthly billing cycles inherent in subscription/vendor data, outperforming simple moving averages.
* **Performance:**
  * **Netting AP:** Stable forecast (MAE ~$900k).
  * **AR:** High volatility (MAPE ~137%), necessitating the "Risk Buffer" recommendation.

### 3. Anomaly Detection

* **Method:** Z-Score analysis on forecast residuals.
* **Threshold:** Deviations $> 2.0σ flagged as anomalies.
* **Drill-Down:** Automated scripts trace anomalous *weeks* back to the specific *transactions* and *entities* (e.g., identifying the KR10 $3.3M spike on Oct 20).

