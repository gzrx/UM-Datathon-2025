"""
COMPREHENSIVE CASH FLOW ANALYSIS - UM Datathon 2025
Addresses ALL competition requirements in one integrated pipeline.

Features:
- Cash Flow Classification (Operating/Financing)
- Multi-Model Forecasting (HW, ARIMA, SARIMA, Prophet)
- Time-Series Cross-Validation
- Seasonality & Stationarity Analysis
- Category-Level Bottom-Up Forecasting
- Anomaly Detection (Z-Score + IQR)
- Duplicate Transaction Detection
- Entity Risk Profiling

Author: [Your Team Name]
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings("ignore")

# Optional: Prophet (install with: pip install prophet)
try:
    from prophet import Prophet

    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

# ==========================================
# BRAND COLOR PALETTE (Global)
# ==========================================
BRAND_COLORS = {
    "mulberry": "#830051",
    "lime_green": "#C4D600",
    "magenta": "#D0006F",
    "gold": "#F0AB00",
    "graphite": "#3C4242",
    "navy": "#003865",
    "light_blue": "#68D2DF",
    "purple": "#3C1053",
    "platinum": "#9DB0AC",
    "off_white": "#F8F8F8",
    "light_grey": "#D2D2D2",
}

# ==========================================
# CONFIGURATION
# ==========================================
CLEANED_FILE = "output/cleaned_main_dataset.csv"
BALANCE_FILE = "data/Datathon Dataset_Data - Cash Balance.csv"
LINKAGE_FILE = "data/Datathon Dataset_Others - Category Linkage.csv"
VALIDATION_WEEKS = 4
FORECAST_HORIZON_1M = 4  # 1 month
FORECAST_HORIZON_6M = 24  # 6 months
N_CV_SPLITS = 5  # Number of cross-validation folds

# Categories to forecast individually (top volume drivers)
FORECAST_CATEGORIES = ["AR", "Netting AP", "AP", "Payroll", "Loan receipt"]

# ==========================================
# CATEGORY TO CASH FLOW STATEMENT MAPPING
# Operating/Investing/Financing Classification
# ==========================================
CASHFLOW_CLASSIFICATION = {
    # OPERATING ACTIVITIES
    "AR": "Operating",
    "AP": "Operating",
    "Netting AP": "Operating",
    "Netting AR": "Operating",
    "Netting AP - NTI cross charge": "Operating",
    "Netting AP - Stock": "Operating",
    "Netting AP - Others": "Operating",
    "Non-Netting AP": "Operating",
    "Non-Netting AR": "Operating",
    "Netting AR - Others": "Operating",
    "Tax payable": "Operating",
    "Custom and Duty": "Operating",
    "Payroll": "Operating",
    "Statutory contribution": "Operating",
    "Bank charges": "Operating",
    "Other receipt": "Operating",
    # FINANCING ACTIVITIES
    "Loan receipt": "Financing",
    "Loan payment": "Financing",
    "Interest charges": "Financing",
    "Interest income": "Financing",
    "Loan payment and interest charges": "Financing",
    "Loan receipt and interest charges": "Financing",
    "Loan receipt and interest": "Financing",
    "Loan repayment": "Financing",
    "Dividend Payout": "Financing",
}

print("=" * 60)
print("  COMPREHENSIVE CASH FLOW ANALYSIS - UM Datathon 2025")
print("=" * 60)

# ==========================================
# SECTION 1: DATA LOADING & PREPARATION
# ==========================================
print("\n[SECTION 1] Loading Data...")

df = pd.read_csv(CLEANED_FILE, parse_dates=["Pstng Date"], low_memory=False)
df_balance = pd.read_csv(BALANCE_FILE)
df_linkage = pd.read_csv(LINKAGE_FILE)

# Calculate TOTAL Starting Balance (Critical Fix!)
starting_balance = df_balance["Carryforward Balance (USD)"].sum()
print(f"   Starting Cash Balance (Carryforward): ${starting_balance:,.2f}")

# Add Cash Flow Classification
df["CF_Classification"] = df["Category"].map(CASHFLOW_CLASSIFICATION).fillna("Other")

# Weekly aggregation
df["Week_Start"] = df["Pstng Date"] - pd.to_timedelta(
    df["Pstng Date"].dt.weekday, unit="D"
)

# ==========================================
# SECTION 2: OPERATING/INVESTING/FINANCING VIEW
# ==========================================
print("\n[SECTION 2] Cash Flow Statement Classification...")

cf_summary = df.groupby("CF_Classification")["Amount in USD"].agg(
    ["sum", "count", "mean", "std"]
)
cf_summary.columns = [
    "Total Flow (USD)",
    "Transaction Count",
    "Avg Transaction",
    "Std Dev",
]
cf_summary = cf_summary.sort_values("Total Flow (USD)", ascending=False)

print("\n   Cash Flow by Activity Type:")
print("-" * 50)
for idx, row in cf_summary.iterrows():
    flow_type = "INFLOW" if row["Total Flow (USD)"] > 0 else "OUTFLOW"
    print(f"   {idx:12} | ${row['Total Flow (USD)']:>15,.0f} | {flow_type}")

# ==========================================
# SECTION 3: WEEKLY TIME SERIES WITH TRUE BALANCE
# ==========================================
print("\n[SECTION 3] Building Weekly Time Series with TRUE Starting Balance...")

weekly_df = df.groupby("Week_Start")["Amount in USD"].sum().reset_index()
weekly_df = weekly_df.sort_values("Week_Start").set_index("Week_Start")
weekly_df.index.freq = "W-MON"
weekly_df.columns = ["Net_Cash_Flow"]

# CRITICAL FIX: Start from actual carryforward balance
weekly_df["Ending_Balance"] = weekly_df["Net_Cash_Flow"].cumsum() + starting_balance

print(f"   First Week: {weekly_df.index[0].date()}")
print(f"   Last Week:  {weekly_df.index[-1].date()}")
print(f"   Initial Balance:  ${starting_balance:,.0f}")
print(f"   Final Balance:    ${weekly_df['Ending_Balance'].iloc[-1]:,.0f}")

# ==========================================
# SECTION 4: SEASONALITY & STATIONARITY ANALYSIS
# ==========================================
print("\n[SECTION 4] Seasonality & Stationarity Analysis...")

series = weekly_df["Net_Cash_Flow"].fillna(0)

# Augmented Dickey-Fuller Test for Stationarity
adf_result = adfuller(series, autolag="AIC")
print(f"\n   Stationarity Test (ADF):")
print(f"   - ADF Statistic: {adf_result[0]:.4f}")
print(f"   - p-value: {adf_result[1]:.4f}")
print(
    f"   - Stationary: {'Yes' if adf_result[1] < 0.05 else 'No (may need differencing)'}"
)

# Seasonal Decomposition
seasonal_strength = 0
trend_strength = 0
if len(series) >= 8:
    try:
        decomposition = seasonal_decompose(series, model="additive", period=4)
        seasonal_strength = 1 - (
            decomposition.resid.var()
            / (decomposition.seasonal + decomposition.resid).var()
        )
        trend_strength = 1 - (
            decomposition.resid.var()
            / (decomposition.trend.dropna() + decomposition.resid.dropna()).var()
        )

        print(f"\n   Decomposition Analysis (Period=4 weeks/Monthly):")
        print(f"   - Seasonal Strength: {seasonal_strength:.2%}")
        print(f"   - Trend Strength: {trend_strength:.2%}")

        # Save decomposition plot with brand colors
        fig_decomp, axes = plt.subplots(4, 1, figsize=(14, 10))
        fig_decomp.patch.set_facecolor(BRAND_COLORS["off_white"])
        for ax in axes:
            ax.set_facecolor(BRAND_COLORS["off_white"])
            ax.grid(True, alpha=0.3, color=BRAND_COLORS["light_grey"]) 

        decomposition.observed.plot(
            ax=axes[0],
            title="Observed",
            color=BRAND_COLORS["graphite"],
            linewidth=1.8,
        )
        axes[0].set_title("Observed", fontsize=12, fontweight="bold")

        decomposition.trend.plot(
            ax=axes[1],
            title="Trend",
            color=BRAND_COLORS["navy"],
            linewidth=2.0,
        )
        axes[1].set_title("Trend", fontsize=12, fontweight="bold")

        decomposition.seasonal.plot(
            ax=axes[2],
            title="Seasonal (4-Week Cycle)",
            color=BRAND_COLORS["lime_green"],
            linewidth=1.8,
        )
        axes[2].set_title("Seasonal (4-Week Cycle)", fontsize=12, fontweight="bold")

        decomposition.resid.plot(
            ax=axes[3],
            title="Residual",
            color=BRAND_COLORS["magenta"],
            linewidth=1.6,
        )
        axes[3].set_title("Residual", fontsize=12, fontweight="bold")

        plt.tight_layout()
        fig_decomp.savefig("output/seasonality_decomposition.png", dpi=150, bbox_inches="tight")
        print("   -> Decomposition plot saved: output/seasonality_decomposition.png")
        plt.close(fig_decomp)
    except Exception as e:
        print(f"   Decomposition failed: {e}")

# Monthly Pattern Analysis (Full Table)
df["Month"] = df["Pstng Date"].dt.month
monthly_pattern = df.groupby("Month")["Amount in USD"].agg(["mean", "std", "sum"])
monthly_pattern.columns = ["Avg Flow", "Volatility", "Total Flow"]

print("\n   Monthly Cash Flow Patterns:")
print("-" * 50)
for month, row in monthly_pattern.iterrows():
    direction = "INFLOW" if row["Avg Flow"] > 0 else "OUTFLOW"
    print(
        f"   Month {month:2d}: Avg=${row['Avg Flow']:>12,.0f} | Vol=${row['Volatility']:>10,.0f} | {direction}"
    )

# Day of Week Pattern (for payroll, etc.)
df["DayOfWeek"] = df["Pstng Date"].dt.dayofweek
dow_pattern = df.groupby("DayOfWeek")["Amount in USD"].sum()
dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
print("\n   Day-of-Week Cash Flow Concentration:")
for dow, total in dow_pattern.items():
    pct = abs(total) / dow_pattern.abs().sum() * 100
    print(f"   {dow_names[dow]}: ${total:>15,.0f} ({pct:.1f}%)")

# ==========================================
# SECTION 5: ENTITY-LEVEL ANALYSIS
# ==========================================
print("\n[SECTION 5] Entity-Level Cash Flow Analysis...")

entity_summary = (
    df.groupby("Name").agg({"Amount in USD": ["sum", "count", "std"]}).round(2)
)
entity_summary.columns = ["Net Flow (USD)", "Transactions", "Volatility (Std)"]
entity_summary = entity_summary.sort_values("Volatility (Std)", ascending=False)

print("\n   Entity Risk Profile (Sorted by Volatility):")
print("-" * 60)
for name, row in entity_summary.head(5).iterrows():
    print(
        f"   {name}: Net=${row['Net Flow (USD)']:>12,.0f} | Txns={row['Transactions']:>5} | Volatility=${row['Volatility (Std)']:>10,.0f}"
    )

# ==========================================
# SECTION 6: DUPLICATE DETECTION
# ==========================================
print("\n[SECTION 6] Duplicate Transaction Detection...")

# Method 1: Exact duplicates on key fields
dup_cols = ["Pstng Date", "Name", "Category", "Amount in doc. curr.", "DocumentNo"]
df["is_potential_duplicate"] = df.duplicated(subset=dup_cols, keep=False)
duplicates = df[df["is_potential_duplicate"]].copy()

# Method 2: Same amount on same day (different documents)
df["date_amt_key"] = (
    df["Pstng Date"].astype(str) + "_" + df["Amount in USD"].round(2).astype(str)
)
same_day_same_amt = df.groupby("date_amt_key").filter(lambda x: len(x) > 1)

print(f"   Exact Duplicates Found: {len(duplicates)}")
print(f"   Same Amount/Same Day Transactions: {len(same_day_same_amt)}")

if len(duplicates) > 0:
    print("\n   Top Potential Duplicate Entries:")
    sample = duplicates.head(5)[
        ["Pstng Date", "Name", "Category", "Amount in USD", "DocumentNo"]
    ]
    print(sample.to_string(index=False))

# ==========================================
# SECTION 7: TIME-SERIES CROSS-VALIDATION
# ==========================================
print("\n[SECTION 7] Time Series Forecasting (Multi-Model + Cross-Validation)...")

series = weekly_df["Net_Cash_Flow"].fillna(0)


# Time-Series Cross-Validation Function
def time_series_cv(series, n_splits=5, test_size=4):
    """Expanding window cross-validation for time series."""
    n = len(series)
    min_train_size = n - (n_splits * test_size)
    if min_train_size < 10:
        n_splits = max(2, (n - 10) // test_size)
    folds = []
    for i in range(n_splits):
        test_end = n - (i * test_size)
        test_start = test_end - test_size
        train_end = test_start
        if train_end < 10:
            break
        folds.append(
            {
                "train": series.iloc[:train_end],
                "test": series.iloc[test_start:test_end],
                "fold": n_splits - i,
            }
        )
    return list(reversed(folds))


def evaluate_model_cv(series, model_fn, model_name, n_splits=5):
    """Evaluate model using time-series cross-validation."""
    folds = time_series_cv(series, n_splits=n_splits)
    mae_scores = []
    for fold in folds:
        try:
            model = model_fn(fold["train"])
            predictions = model.forecast(len(fold["test"]))
            mae_scores.append(mean_absolute_error(fold["test"], predictions))
        except:
            continue
    return {
        "model": model_name,
        "mae_mean": np.mean(mae_scores) if mae_scores else np.inf,
        "mae_std": np.std(mae_scores) if mae_scores else np.inf,
        "n_folds": len(mae_scores),
    }


# Model definitions
def hw_model(train):
    return ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=4
    ).fit()


def ses_model(train):
    return SimpleExpSmoothing(train).fit()


def arima_model(train):
    return ARIMA(train, order=(2, 1, 2)).fit()


def sarima_model(train):
    return SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 4)).fit(disp=False)


print(f"\n   Running {N_CV_SPLITS}-Fold Time-Series Cross-Validation...")
print("-" * 70)

cv_results = []

# Evaluate all models with CV
result = evaluate_model_cv(series, hw_model, "Holt-Winters", N_CV_SPLITS)
cv_results.append(result)
print(
    f"   {result['model']:25} | MAE: ${result['mae_mean']:>10,.0f} ± ${result['mae_std']:>8,.0f}"
)

result = evaluate_model_cv(series, ses_model, "Simple Exp. Smoothing", N_CV_SPLITS)
cv_results.append(result)
print(
    f"   {result['model']:25} | MAE: ${result['mae_mean']:>10,.0f} ± ${result['mae_std']:>8,.0f}"
)

result = evaluate_model_cv(series, arima_model, "ARIMA(2,1,2)", N_CV_SPLITS)
cv_results.append(result)
print(
    f"   {result['model']:25} | MAE: ${result['mae_mean']:>10,.0f} ± ${result['mae_std']:>8,.0f}"
)

try:
    result = evaluate_model_cv(
        series, sarima_model, "SARIMA(1,1,1)(1,0,1,4)", N_CV_SPLITS
    )
    cv_results.append(result)
    print(
        f"   {result['model']:25} | MAE: ${result['mae_mean']:>10,.0f} ± ${result['mae_std']:>8,.0f}"
    )
except Exception as e:
    print(f"   SARIMA: Failed - {e}")

# Prophet (if available)
if PROPHET_AVAILABLE:

    def prophet_model_fn(train):
        class ProphetWrapper:
            def __init__(self, train):
                prophet_df = pd.DataFrame({"ds": train.index, "y": train.values})
                self.model = Prophet(
                    yearly_seasonality=False,
                    weekly_seasonality=False,
                    daily_seasonality=False,
                    seasonality_mode="additive",
                )
                self.model.add_seasonality(name="monthly", period=4, fourier_order=3)
                self.model.fit(prophet_df)

            def forecast(self, steps):
                future = self.model.make_future_dataframe(periods=steps, freq="W-MON")
                forecast = self.model.predict(future)
                return pd.Series(forecast["yhat"].iloc[-steps:].values)

        return ProphetWrapper(train)

    result = evaluate_model_cv(series, prophet_model_fn, "Prophet", N_CV_SPLITS)
    cv_results.append(result)
    print(
        f"   {result['model']:25} | MAE: ${result['mae_mean']:>10,.0f} ± ${result['mae_std']:>8,.0f}"
    )

# Find best model
best_cv_result = min(cv_results, key=lambda x: x["mae_mean"])
best_model_name = best_cv_result["model"]
best_mae = best_cv_result["mae_mean"]

print(f"\n   >> BEST MODEL (by CV): {best_model_name} (MAE: ${best_mae:,.0f})")

# ==========================================
# SECTION 8: CATEGORY-LEVEL FORECASTING (BOTTOM-UP)
# ==========================================
print("\n[SECTION 8] Category-Level Forecasting (Bottom-Up Approach)...")

weekly_by_cat = (
    df.groupby(["Week_Start", "Category"])["Amount in USD"].sum().unstack(fill_value=0)
)
weekly_by_cat = weekly_by_cat.sort_index()
weekly_by_cat.index.freq = "W-MON"

category_forecasts = {}
category_metrics = {}

for cat in FORECAST_CATEGORIES:
    if cat not in weekly_by_cat.columns:
        continue
    cat_series = weekly_by_cat[cat].fillna(0)
    train = cat_series.iloc[:-4]
    test = cat_series.iloc[-4:]

    try:
        model = ExponentialSmoothing(
            train, trend="add", seasonal="add", seasonal_periods=4
        ).fit()
        pred = model.forecast(len(test))
        mae = mean_absolute_error(test, pred)

        full_model = ExponentialSmoothing(
            cat_series, trend="add", seasonal="add", seasonal_periods=4
        ).fit()
        forecast_6m = full_model.forecast(FORECAST_HORIZON_6M)

        category_forecasts[cat] = forecast_6m
        category_metrics[cat] = {
            "mae": mae,
            "mean": cat_series.mean(),
            "std": cat_series.std(),
        }
    except Exception as e:
        print(f"   {cat}: Forecasting failed - {e}")

print("\n   Category-Level Forecast Accuracy:")
print("-" * 60)
for cat, metrics in category_metrics.items():
    mape_approx = (
        (metrics["mae"] / abs(metrics["mean"])) * 100
        if metrics["mean"] != 0
        else np.inf
    )
    print(f"   {cat:15} | MAE: ${metrics['mae']:>12,.0f} | MAPE: {mape_approx:>6.1f}%")

# Bottom-Up Aggregation
if category_forecasts:
    bottom_up_forecast = pd.DataFrame(category_forecasts).sum(axis=1)
    print(f"\n   Bottom-Up 6-Month Total: ${bottom_up_forecast.sum():,.0f}")
else:
    bottom_up_forecast = None

# Store all projections for later comparison
projections = {}

# ==========================================
# SECTION 9: ENSEMBLE FORECASTING
# ==========================================
print("\n[SECTION 9] Generating Ensemble Forecasts (1-Month and 6-Month)...")

# Create ensemble from multiple models for more robust predictions
forecast_models = {}

# Holt-Winters
hw_full = ExponentialSmoothing(
    series, trend="add", seasonal="add", seasonal_periods=4
).fit()
forecast_models["HW"] = hw_full.forecast(FORECAST_HORIZON_6M)

# ARIMA
try:
    arima_full = ARIMA(series, order=(2, 1, 2)).fit()
    forecast_models["ARIMA"] = arima_full.forecast(FORECAST_HORIZON_6M)
except:
    pass

# SARIMA (Best performing)
try:
    sarima_full = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 0, 1, 4)).fit(
        disp=False
    )
    forecast_models["SARIMA"] = sarima_full.forecast(FORECAST_HORIZON_6M)
except:
    pass

# Simple Exponential Smoothing
ses_full = SimpleExpSmoothing(series).fit()
forecast_models["SES"] = ses_full.forecast(FORECAST_HORIZON_6M)

# Prophet (if available)
if PROPHET_AVAILABLE:
    try:
        prophet_df = pd.DataFrame({"ds": series.index, "y": series.values})
        prophet_model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="additive",
        )
        prophet_model.add_seasonality(name="monthly", period=4, fourier_order=3)
        prophet_model.fit(prophet_df)
        future = prophet_model.make_future_dataframe(
            periods=FORECAST_HORIZON_6M, freq="W-MON"
        )
        prophet_forecast = prophet_model.predict(future)
        forecast_models["Prophet"] = pd.Series(
            prophet_forecast["yhat"].iloc[-FORECAST_HORIZON_6M:].values,
            index=forecast_models["HW"].index,
        )
    except Exception as e:
        print(f"   Prophet forecasting failed: {e}")

# Ensemble Average
forecast_df = pd.DataFrame(forecast_models)
forecast_6m = forecast_df.mean(axis=1)
forecast_1m = forecast_6m.iloc[:FORECAST_HORIZON_1M]

# Keep best single model for comparison
full_model = sarima_full if "SARIMA" in forecast_models else hw_full

print(f"   Ensemble uses {len(forecast_models)} models: {list(forecast_models.keys())}")

# Project ending balance
last_balance = weekly_df["Ending_Balance"].iloc[-1]
projected_balance_1m = forecast_1m.cumsum() + last_balance
projected_balance_6m = forecast_6m.cumsum() + last_balance

print(f"\n   1-MONTH FORECAST (Next 4 Weeks):")
print(f"   Expected Net Cash Flow:  ${forecast_1m.sum():>15,.0f}")
print(f"   Projected Ending Balance: ${projected_balance_1m.iloc[-1]:>15,.0f}")

print(f"\n   6-MONTH FORECAST (Next 24 Weeks):")
print(f"   Expected Net Cash Flow:  ${forecast_6m.sum():>15,.0f}")
print(f"   Projected Ending Balance: ${projected_balance_6m.iloc[-1]:>15,.0f}")

# Store projections for comparison
projections["Ensemble"] = projected_balance_6m
projections["Holt-Winters"] = forecast_models["HW"].cumsum() + last_balance
if bottom_up_forecast is not None:
    projections["Bottom-Up"] = bottom_up_forecast.cumsum() + last_balance

# Liquidity Risk Assessment with Weeks Until Crisis
min_projected = projected_balance_6m.min()
weeks_until_crisis = "N/A"
if (projected_balance_6m < 0).any():
    crisis_idx = (projected_balance_6m < 0).idxmax()
    weeks_until_crisis = (crisis_idx - weekly_df.index[-1]).days // 7
    print(f"\n   ⚠️ LIQUIDITY WARNING: Balance may drop to ${min_projected:,.0f}")
    print(
        f"   ⚠️ Weeks Until Crisis: {weeks_until_crisis} weeks (around {crisis_idx.date()})"
    )
else:
    print(f"\n   ✓ Liquidity appears stable. Minimum projected: ${min_projected:,.0f}")

print("\n   6-Month Projected Ending Balances (All Models):")
print("-" * 60)
for name, proj in projections.items():
    min_bal = proj.min()
    end_bal = proj.iloc[-1]
    risk = "⚠️ LIQUIDITY RISK" if min_bal < 0 else "✓ OK"
    print(f"   {name:15} | End: ${end_bal:>12,.0f} | Min: ${min_bal:>12,.0f} | {risk}")

# ==========================================
# SECTION 10: ANOMALY DETECTION (IMPROVED)
# ==========================================
print("\n[SECTION 10] Anomaly Detection (Z-Score + IQR Methods)...")

# Method 1: Z-Score
residuals = series - full_model.fittedvalues
z_scores = (residuals - residuals.mean()) / residuals.std()
anomalies_zscore = series[np.abs(z_scores) > 2.0]

# Method 2: IQR (Interquartile Range)
Q1 = series.quantile(0.25)
Q3 = series.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
anomalies_iqr = series[(series < lower_bound) | (series > upper_bound)]

print(f"\n   Anomalies Detected:")
print(f"   - Z-Score Method (>2 std): {len(anomalies_zscore)} weeks")
print(f"   - IQR Method (1.5×IQR):    {len(anomalies_iqr)} weeks")

# Combined unique anomalies
all_anomaly_dates = set(anomalies_zscore.index) | set(anomalies_iqr.index)
print(f"   - Combined Unique:         {len(all_anomaly_dates)} weeks")

# ==========================================
# SECTION 11: KEY DRIVERS ANALYSIS
# ==========================================
print("\n[SECTION 11] Key Drivers of Cash Flow...")

# Category-level weekly analysis
weekly_by_cat = (
    df.groupby(["Week_Start", "Category"])["Amount in USD"].sum().unstack(fill_value=0)
)

# Calculate contribution to volatility
cat_volatility = weekly_by_cat.std().sort_values(ascending=False)
cat_volume = weekly_by_cat.abs().sum().sort_values(ascending=False)

print("\n   Top 5 Categories by Volatility (Risk Drivers):")
for i, (cat, vol) in enumerate(cat_volatility.head(5).items(), 1):
    print(f"   {i}. {cat}: ${vol:,.0f}")

print("\n   Top 5 Categories by Volume (Scale Drivers):")
for i, (cat, vol) in enumerate(cat_volume.head(5).items(), 1):
    print(f"   {i}. {cat}: ${vol:,.0f}")

# ==========================================
# SECTION 12: ADVANCED VISUALIZATION (12-Panel Dashboard)
# ==========================================
print("\n[SECTION 12] Generating Advanced Dashboard Visualizations...")

# Color series tints
MAGENTA_TINTS = ["#D0006F", "#DA338C", "#E366A9", "#EC99C5", "#F6CCE2"]
MULBERRY_TINTS = ["#830051", "#9A3374", "#B36697", "#CC99B9", "#E6CCDC"]
LIME_TINTS = ["#C4D600", "#D0DE33", "#DCE766", "#E7EF99", "#F3F7CC"]
GOLD_TINTS = ["#F0AB00", "#F3BC33", "#F6CD66", "#F9DD99", "#FCEECC"]

# Plot 1: Multi-Model Forecast Comparison
fig1, ax1 = plt.subplots(figsize=(10, 6))
fig1.patch.set_facecolor(BRAND_COLORS["off_white"])
ax1.set_facecolor(BRAND_COLORS["off_white"])
ax1.plot(
    series.index,
    series,
    label="Actual",
    color=BRAND_COLORS["graphite"],
    alpha=0.8,
    linewidth=2,
)
model_colors = [
    BRAND_COLORS["navy"],
    BRAND_COLORS["purple"],
    BRAND_COLORS["mulberry"],
    BRAND_COLORS["light_blue"],
    BRAND_COLORS["gold"],
]
for i, (name, forecast) in enumerate(forecast_models.items()):
    ax1.plot(
        forecast.index,
        forecast,
        label=name,
        color=model_colors[i % len(model_colors)],
        alpha=0.8,
        linewidth=1.5,
    )
ax1.plot(
    forecast_6m.index,
    forecast_6m,
    label="Ensemble",
    color=BRAND_COLORS["magenta"],
    linewidth=2.5,
    linestyle="--",
)
ax1.axhline(0, color=BRAND_COLORS["platinum"], linestyle=":", alpha=0.5)
ax1.set_title("Multi-Model Forecast Comparison", fontsize=14, fontweight="bold")
ax1.set_ylabel("Weekly Net Cash Flow (USD)")
ax1.legend(loc="upper left", framealpha=0.95)
ax1.grid(True, alpha=0.3, color=BRAND_COLORS["light_grey"])

plt.tight_layout()
fig1.savefig("output/plot_01_multi_model_forecast.png", dpi=150, bbox_inches="tight")
plt.close(fig1)

# Plot 2: Projected Cash Balance (All Models)
fig2, ax2 = plt.subplots(figsize=(10, 6))
fig2.patch.set_facecolor(BRAND_COLORS["off_white"])
ax2.set_facecolor(BRAND_COLORS["off_white"])
actual_balance = series.cumsum() + starting_balance
ax2.plot(
    actual_balance.index,
    actual_balance,
    label="Actual Balance",
    color=BRAND_COLORS["navy"],
    linewidth=2.5,
)
proj_colors = [
    BRAND_COLORS["magenta"],
    BRAND_COLORS["purple"],
    BRAND_COLORS["light_blue"],
]
for i, (name, proj) in enumerate(projections.items()):
    ax2.plot(
        proj.index,
        proj,
        label=f"{name} Projection",
        color=proj_colors[i % len(proj_colors)],
        alpha=0.8,
        linewidth=1.5,
        linestyle="--",
    )
ax2.axhline(
    0,
    color=BRAND_COLORS["magenta"],
    linestyle=":",
    label="Zero Balance (Crisis)",
    linewidth=2,
)
ax2.axhline(starting_balance, color=BRAND_COLORS["gold"], linestyle=":", alpha=0.5)
ax2.fill_between(
    projections["Ensemble"].index,
    projections["Ensemble"],
    0,
    where=(projections["Ensemble"] < 0),
    color=BRAND_COLORS["magenta"],
    alpha=0.2,
    label="Deficit Zone",
)
ax2.set_title("Projected Cash Position (All Models)", fontsize=14, fontweight="bold")
ax2.set_ylabel("Cumulative Cash Balance (USD)")
ax2.legend(loc="lower left", framealpha=0.95)
ax2.grid(True, alpha=0.3, color=BRAND_COLORS["light_grey"])

plt.tight_layout()
fig2.savefig("output/plot_02_projected_cash_balance.png", dpi=150, bbox_inches="tight")
plt.close(fig2)

# Plot 3: Category-Level Forecasts
fig3, ax3 = plt.subplots(figsize=(10, 6))
fig3.patch.set_facecolor(BRAND_COLORS["off_white"])
ax3.set_facecolor(BRAND_COLORS["off_white"])
# Use contrasting colors from brand palette for better distinction
cat_colors = [
    BRAND_COLORS["magenta"],
    BRAND_COLORS["navy"],
    BRAND_COLORS["lime_green"],
    BRAND_COLORS["gold"],
    BRAND_COLORS["purple"],
]
for i, (cat, forecast) in enumerate(category_forecasts.items()):
    ax3.plot(
        forecast.index,
        forecast.cumsum(),
        label=cat,
        color=cat_colors[i % len(cat_colors)],
        linewidth=2.5,
    )
ax3.set_title(
    "Category-Level 6-Month Cumulative Forecast", fontsize=14, fontweight="bold"
)
ax3.set_ylabel("Cumulative Amount (USD)")
ax3.legend(framealpha=0.95)
ax3.grid(True, alpha=0.3, color=BRAND_COLORS["light_grey"])

plt.tight_layout()
fig3.savefig("output/plot_03_category_forecasts.png", dpi=150, bbox_inches="tight")
plt.close(fig3)

# Plot 4: Monthly Seasonality Pattern
fig4, ax4 = plt.subplots(figsize=(10, 6))
fig4.patch.set_facecolor(BRAND_COLORS["off_white"])
ax4.set_facecolor(BRAND_COLORS["off_white"])
monthly_avg = df.groupby(df["Pstng Date"].dt.month)["Amount in USD"].mean()
colors = [
    BRAND_COLORS["lime_green"] if x > 0 else BRAND_COLORS["magenta"]
    for x in monthly_avg
]
bars = ax4.bar(
    monthly_avg.index,
    monthly_avg.values / 1000,
    color=colors,
    alpha=0.8,
    edgecolor=BRAND_COLORS["graphite"],
    linewidth=0.5,
)
ax4.set_xlabel("Month")
ax4.set_ylabel("Average Cash Flow (Thousands USD)")
ax4.set_title("Monthly Seasonality Pattern", fontsize=14, fontweight="bold")
ax4.axhline(0, color=BRAND_COLORS["graphite"], linewidth=1)
ax4.set_xticks(range(1, 13))
ax4.grid(True, alpha=0.3, axis="y", color=BRAND_COLORS["light_grey"])

plt.tight_layout()
fig4.savefig("output/plot_04_monthly_seasonality.png", dpi=150, bbox_inches="tight")
plt.close(fig4)

# Plot 5: Cross-Validation Results
fig5, ax5 = plt.subplots(figsize=(10, 6))
fig5.patch.set_facecolor(BRAND_COLORS["off_white"])
ax5.set_facecolor(BRAND_COLORS["off_white"])
cv_df = pd.DataFrame(cv_results)
bars5 = ax5.barh(
    cv_df["model"],
    cv_df["mae_mean"] / 1e6,
    xerr=cv_df["mae_std"] / 1e6,
    color=BRAND_COLORS["purple"],
    alpha=0.8,
    capsize=5,
    error_kw={"ecolor": BRAND_COLORS["mulberry"], "linewidth": 2},
)
ax5.set_xlabel("MAE (Million USD)")
ax5.set_title("Model Comparison (Cross-Validation MAE)", fontsize=14, fontweight="bold")
ax5.grid(True, alpha=0.3, axis="x", color=BRAND_COLORS["light_grey"])
# Highlight best model
best_idx = cv_df["mae_mean"].idxmin()
bars5[best_idx].set_color(BRAND_COLORS["lime_green"])

plt.tight_layout()
fig5.savefig("output/plot_05_cv_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig5)

# Plot 6: Forecast Uncertainty (Fan Chart)
fig6, ax6 = plt.subplots(figsize=(10, 6))
fig6.patch.set_facecolor(BRAND_COLORS["off_white"])
ax6.set_facecolor(BRAND_COLORS["off_white"])
ax6.plot(
    series.index,
    series,
    label="Actual",
    color=BRAND_COLORS["graphite"],
    alpha=0.8,
    linewidth=1.5,
)
ax6.plot(
    forecast_6m.index,
    forecast_6m,
    label="Ensemble Forecast",
    color=BRAND_COLORS["navy"],
    linewidth=2.5,
)
# Create confidence bands from model spread
forecast_spread_df = pd.DataFrame(forecast_models)
lower_bound = forecast_spread_df.min(axis=1)
upper_bound = forecast_spread_df.max(axis=1)
ax6.fill_between(
    forecast_6m.index,
    lower_bound,
    upper_bound,
    color=BRAND_COLORS["light_blue"],
    alpha=0.3,
    label="Model Spread (Uncertainty)",
)
ax6.scatter(
    list(all_anomaly_dates),
    [series[d] for d in all_anomaly_dates if d in series.index],
    color=BRAND_COLORS["magenta"],
    s=100,
    zorder=5,
    label="Anomalies",
    marker="D",
    edgecolor=BRAND_COLORS["mulberry"],
)
ax6.axhline(0, color=BRAND_COLORS["platinum"], linestyle=":", alpha=0.5)
ax6.set_title("Forecast with Uncertainty Bands", fontsize=14, fontweight="bold")
ax6.set_ylabel("Weekly Net Cash Flow (USD)")
ax6.legend(framealpha=0.95)
ax6.grid(True, alpha=0.3, color=BRAND_COLORS["light_grey"])

plt.tight_layout()
fig6.savefig("output/plot_06_forecast_uncertainty.png", dpi=150, bbox_inches="tight")
plt.close(fig6)

# Plot 7: Cash Flow by Activity Type (Operating/Financing)
fig7, ax7 = plt.subplots(figsize=(10, 6))
fig7.patch.set_facecolor(BRAND_COLORS["off_white"])
ax7.set_facecolor(BRAND_COLORS["off_white"])
cf_plot = cf_summary["Total Flow (USD)"] / 1e6
colors7 = [
    BRAND_COLORS["lime_green"] if x > 0 else BRAND_COLORS["magenta"] for x in cf_plot
]
bars7 = ax7.barh(
    cf_plot.index,
    cf_plot.values,
    color=colors7,
    alpha=0.8,
    edgecolor=BRAND_COLORS["graphite"],
    linewidth=0.5,
)
ax7.set_xlabel("Million USD")
ax7.set_title("Cash Flow by Activity Type", fontsize=14, fontweight="bold")
ax7.axvline(0, color=BRAND_COLORS["graphite"], linewidth=1.5)
for bar, val in zip(bars7, cf_plot.values):
    ax7.text(
        (-0.4 if val > 0 else 0.4),
        bar.get_y() + bar.get_height() / 2,
        f"${val:.1f}M",
        va="center",
        ha="left" if val > 0 else "right",
        fontsize=11,
        fontweight="bold",
        color=BRAND_COLORS["graphite"],
    )
ax7.grid(True, alpha=0.3, axis="x", color=BRAND_COLORS["light_grey"])

plt.tight_layout()
fig7.savefig("output/plot_07_activity_type.png", dpi=150, bbox_inches="tight")
plt.close(fig7)

# Plot 8: Entity Risk Profile (by Cash Flow Volatility)
fig8, ax8 = plt.subplots(figsize=(10, 6))
fig8.patch.set_facecolor(BRAND_COLORS["off_white"])
ax8.set_facecolor(BRAND_COLORS["off_white"])
top_entities = entity_summary.head(10)
ax8.barh(
    top_entities.index,
    top_entities["Volatility (Std)"] / 1000,
    color=BRAND_COLORS["mulberry"],
    alpha=0.8,
    edgecolor=BRAND_COLORS["purple"],
    linewidth=0.5,
)
ax8.set_xlabel("Volatility (Thousands USD)")
ax8.set_title(
    "Entity Risk Profile (Top 10 by Volatility)", fontsize=14, fontweight="bold"
)
ax8.grid(True, alpha=0.3, axis="x", color=BRAND_COLORS["light_grey"])

plt.tight_layout()
fig8.savefig("output/plot_08_entity_risk.png", dpi=150, bbox_inches="tight")
plt.close(fig8)

# Plot 9: WATERFALL CHART - Cash Flow Bridge (Executive Favorite)
fig9, ax9 = plt.subplots(figsize=(10, 6))
fig9.patch.set_facecolor(BRAND_COLORS["off_white"])
ax9.set_facecolor(BRAND_COLORS["off_white"])
# Calculate category contributions
cat_totals = df.groupby("Category")["Amount in USD"].sum().sort_values()
top_cats = cat_totals.head(5).tolist() + cat_totals.tail(5).tolist()
top_cat_names = list(cat_totals.head(5).index) + list(cat_totals.tail(5).index)

# Waterfall data
waterfall_labels = (
    ["Starting\nBalance"] + [c[:10] for c in top_cat_names] + ["Ending\nBalance"]
)
waterfall_values = (
    [starting_balance] + top_cats + [weekly_df["Ending_Balance"].iloc[-1]]
)

# Calculate cumulative for positioning
cumulative = [starting_balance]
for v in top_cats:
    cumulative.append(cumulative[-1] + v)
cumulative.append(weekly_df["Ending_Balance"].iloc[-1])

# Colors: lime green for positive, magenta for negative, navy for totals
waterfall_colors = [BRAND_COLORS["navy"]]  # Starting
for v in top_cats:
    waterfall_colors.append(
        BRAND_COLORS["lime_green"] if v > 0 else BRAND_COLORS["magenta"]
    )
waterfall_colors.append(BRAND_COLORS["navy"])  # Ending

# Plot bars
bar_bottoms = (
    [0]
    + [
        min(cumulative[i], cumulative[i] - top_cats[i - 1])
        for i in range(1, len(top_cats) + 1)
    ]
    + [0]
)
bar_heights = (
    [starting_balance]
    + [abs(v) for v in top_cats]
    + [weekly_df["Ending_Balance"].iloc[-1]]
)

bars9 = ax9.bar(
    range(len(waterfall_labels)),
    bar_heights,
    bottom=bar_bottoms,
    color=waterfall_colors,
    alpha=0.8,
    edgecolor=BRAND_COLORS["graphite"],
    linewidth=0.8,
)
ax9.set_xticks(range(len(waterfall_labels)))
ax9.set_xticklabels(waterfall_labels, rotation=45, ha="right", fontsize=9)
ax9.set_ylabel("USD (Millions)")
ax9.set_title(
    "Cash Flow Waterfall: Starting → Ending Balance", fontsize=14, fontweight="bold"
)
ax9.axhline(0, color=BRAND_COLORS["graphite"], linewidth=1.5)
# Format y-axis in millions
ax9.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x/1e6:.1f}M"))
ax9.grid(True, alpha=0.3, axis="y", color=BRAND_COLORS["light_grey"])

plt.tight_layout()
fig9.savefig("output/plot_09_waterfall.png", dpi=150, bbox_inches="tight")
plt.close(fig9)

# Plot 10: HEATMAP - Week × Category Cash Flow Intensity
fig10, ax10 = plt.subplots(figsize=(10, 6))
fig10.patch.set_facecolor(BRAND_COLORS["off_white"])
ax10.set_facecolor(BRAND_COLORS["off_white"])
# Prepare heatmap data (top 8 categories by volume)
top_8_cats = (
    df.groupby("Category")["Amount in USD"].sum().abs().nlargest(8).index.tolist()
)
heatmap_data = weekly_by_cat[top_8_cats].tail(20)  # Last 20 weeks

# Create custom colormap using brand colors
from matplotlib.colors import LinearSegmentedColormap

brand_cmap = LinearSegmentedColormap.from_list(
    "brand_heatmap", [BRAND_COLORS["magenta"], "#FFFFFF", BRAND_COLORS["lime_green"]]
)

# Create heatmap using imshow
heatmap_array = heatmap_data.values.T / 1e6  # Convert to millions
im = ax10.imshow(
    heatmap_array,
    aspect="auto",
    cmap=brand_cmap,
    vmin=-np.percentile(np.abs(heatmap_array), 95),
    vmax=np.percentile(np.abs(heatmap_array), 95),
)
ax10.set_yticks(range(len(top_8_cats)))
ax10.set_yticklabels([c[:12] for c in top_8_cats], fontsize=9)
ax10.set_xlabel("Week")
ax10.set_title(
    "Cash Flow Heatmap (Last 20 Weeks × Top Categories)", fontsize=14, fontweight="bold"
)
# Add colorbar
cbar = plt.colorbar(im, ax=ax10, shrink=0.8)
cbar.set_label("Million USD", fontsize=10)

plt.tight_layout()
fig10.savefig("output/plot_10_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig10)

# Plot 11: CUMULATIVE INFLOWS vs OUTFLOWS RACE
fig11, ax11 = plt.subplots(figsize=(10, 6))
fig11.patch.set_facecolor(BRAND_COLORS["off_white"])
ax11.set_facecolor(BRAND_COLORS["off_white"])
# Separate inflows and outflows
df_inflows = df[df["Amount in USD"] > 0].groupby("Week_Start")["Amount in USD"].sum()
df_outflows = (
    df[df["Amount in USD"] < 0].groupby("Week_Start")["Amount in USD"].sum().abs()
)

# Cumulative
cum_inflows = df_inflows.cumsum()
cum_outflows = df_outflows.cumsum()

ax11.plot(
    cum_inflows.index,
    cum_inflows / 1e6,
    label="Cumulative Inflows",
    color=BRAND_COLORS["lime_green"],
    linewidth=3,
)
ax11.plot(
    cum_outflows.index,
    cum_outflows / 1e6,
    label="Cumulative Outflows",
    color=BRAND_COLORS["magenta"],
    linewidth=3,
)
ax11.fill_between(
    cum_inflows.index,
    cum_inflows / 1e6,
    cum_outflows.reindex(cum_inflows.index).fillna(method="ffill") / 1e6,
    where=(
        cum_inflows > cum_outflows.reindex(cum_inflows.index).fillna(method="ffill")
    ),
    color=BRAND_COLORS["lime_green"],
    alpha=0.2,
    label="Net Positive",
)
ax11.fill_between(
    cum_inflows.index,
    cum_inflows / 1e6,
    cum_outflows.reindex(cum_inflows.index).fillna(method="ffill") / 1e6,
    where=(
        cum_inflows <= cum_outflows.reindex(cum_inflows.index).fillna(method="ffill")
    ),
    color=BRAND_COLORS["magenta"],
    alpha=0.2,
    label="Net Negative",
)
ax11.set_ylabel("Cumulative Amount (Million USD)")
ax11.set_title("Inflows vs Outflows Race", fontsize=14, fontweight="bold")
ax11.legend(loc="upper left", framealpha=0.95)
ax11.grid(True, alpha=0.3, color=BRAND_COLORS["light_grey"])

# Annotate the gap
final_gap = (cum_inflows.iloc[-1] - cum_outflows.iloc[-1]) / 1e6
ax11.annotate(
    f"Gap: ${final_gap:.1f}M",
    xy=(
        cum_inflows.index[-1],
        (cum_inflows.iloc[-1] + cum_outflows.iloc[-1]) / 2 / 1e6,
    ),
    fontsize=12,
    fontweight="bold",
    color=BRAND_COLORS["navy"],
    bbox=dict(
        boxstyle="round",
        facecolor=BRAND_COLORS["gold"],
        alpha=0.9,
        edgecolor=BRAND_COLORS["graphite"],
    ),
)

plt.tight_layout()
fig11.savefig("output/plot_11_inflows_outflows.png", dpi=150, bbox_inches="tight")
plt.close(fig11)

# Plot 12: LIQUIDITY RUNWAY GAUGE
fig12, ax12 = plt.subplots(figsize=(10, 6))
fig12.patch.set_facecolor(BRAND_COLORS["off_white"])
ax12.set_facecolor(BRAND_COLORS["off_white"])
# Calculate liquidity metrics
current_balance = weekly_df["Ending_Balance"].iloc[-1]
avg_weekly_burn = series[series < 0].mean() if (series < 0).any() else -1
weeks_runway = abs(current_balance / avg_weekly_burn) if avg_weekly_burn != 0 else 52

# Create gauge-style visualization using brand colors
gauge_colors = [
    BRAND_COLORS["magenta"],
    BRAND_COLORS["gold"],
    BRAND_COLORS["light_blue"],
    BRAND_COLORS["lime_green"],
]
gauge_labels = [
    "Critical\n(<4 wks)",
    "Warning\n(4-8 wks)",
    "Caution\n(8-16 wks)",
    "Healthy\n(>16 wks)",
]
gauge_ranges = [0, 4, 8, 16, max(52, weeks_runway + 10)]

# Draw gauge segments
for i in range(4):
    theta1 = 180 - (gauge_ranges[i] / gauge_ranges[-1]) * 180
    theta2 = 180 - (gauge_ranges[i + 1] / gauge_ranges[-1]) * 180
    wedge = plt.matplotlib.patches.Wedge(
        (0.5, 0), 0.4, theta2, theta1, width=0.15, color=gauge_colors[i], alpha=0.8
    )
    ax12.add_patch(wedge)

# Draw needle
needle_angle = 180 - (min(weeks_runway, gauge_ranges[-1]) / gauge_ranges[-1]) * 180
needle_rad = np.radians(needle_angle)
ax12.arrow(
    0.5,
    0,
    0.3 * np.cos(needle_rad),
    0.3 * np.sin(needle_rad),
    head_width=0.03,
    head_length=0.02,
    fc=BRAND_COLORS["graphite"],
    ec=BRAND_COLORS["graphite"],
    linewidth=2.5,
)
ax12.plot(0.5, 0, "o", color=BRAND_COLORS["mulberry"], markersize=12)

# Add labels
for i, label in enumerate(gauge_labels):
    mid_angle = (
        180 - ((gauge_ranges[i] + gauge_ranges[i + 1]) / 2 / gauge_ranges[-1]) * 180
    )
    mid_rad = np.radians(mid_angle)
    ax12.text(
        0.5 + 0.5 * np.cos(mid_rad),
        0.5 * np.sin(mid_rad),
        label,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color=BRAND_COLORS["graphite"],
    )

# Display runway value
runway_text = f"{weeks_runway:.0f} Weeks" if weeks_runway < 100 else "52+ Weeks"
runway_color = (
    gauge_colors[0]
    if weeks_runway < 4
    else (
        gauge_colors[1]
        if weeks_runway < 8
        else gauge_colors[2] if weeks_runway < 16 else gauge_colors[3]
    )
)
ax12.text(
    0.5,
    -0.15,
    runway_text,
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold",
    color=runway_color,
    bbox=dict(boxstyle="round", facecolor="white", edgecolor=runway_color, linewidth=3),
)
ax12.text(
    0.5,
    -0.3,
    f"Current Balance: ${current_balance/1e6:.1f}M\nAvg Weekly Burn: ${abs(avg_weekly_burn)/1e6:.2f}M",
    ha="center",
    va="center",
    fontsize=10,
    color=BRAND_COLORS["graphite"],
)

ax12.set_xlim(-0.1, 1.1)
ax12.set_ylim(-0.4, 0.6)
ax12.set_aspect("equal")
ax12.axis("off")
ax12.set_title("Liquidity Runway Gauge", fontsize=14, fontweight="bold", y=0.95)

plt.tight_layout()
fig12.savefig("output/plot_12_liquidity_gauge.png", dpi=150, bbox_inches="tight")
plt.close(fig12)

print("   -> Individual plots saved to output/ folder (12 separate files)")

# ==========================================
# SECTION 13: SUMMARY STATISTICS FOR PRESENTATION
# ==========================================
print("\n" + "=" * 60)
print("  SUMMARY FOR PRESENTATION")
print("=" * 60)

print(
    f"""
KEY FINDINGS:
-------------
1. STARTING CASH POSITION: ${starting_balance:,.0f}
2. CURRENT CASH POSITION:  ${weekly_df['Ending_Balance'].iloc[-1]:,.0f}
3. NET CHANGE (10 MONTHS): ${weekly_df['Ending_Balance'].iloc[-1] - starting_balance:,.0f}

CROSS-VALIDATION RESULTS:
-------------------------
Best Model: {best_model_name}
CV MAE: ${best_cv_result['mae_mean']:,.0f} ± ${best_cv_result['mae_std']:,.0f}
Number of CV Folds: {best_cv_result['n_folds']}

SEASONALITY FINDINGS:
---------------------
- Data Stationarity: {'Yes' if adf_result[1] < 0.05 else 'No - Consider differencing'}
- Seasonal Strength: {seasonal_strength:.2%}

FORECAST RESULTS:
-----------------
- 1-Month Projected Balance: ${projected_balance_1m.iloc[-1]:,.0f}
- 6-Month Projected Balance: ${projected_balance_6m.iloc[-1]:,.0f}
- Ensemble Models Used: {list(forecast_models.keys())}
- Weeks Until Crisis: {weeks_until_crisis}

RISK INDICATORS:
----------------
- Anomalous Weeks Detected: {len(all_anomaly_dates)}
- Potential Duplicate Transactions: {len(duplicates)}
- Highest Volatility Entity: {entity_summary.index[0]}
- Highest Volatility Category: {cat_volatility.index[0]}

CASH FLOW BREAKDOWN:
--------------------
- Operating Activities: ${cf_summary.loc['Operating', 'Total Flow (USD)'] if 'Operating' in cf_summary.index else 0:,.0f}
- Financing Activities: ${cf_summary.loc['Financing', 'Total Flow (USD)'] if 'Financing' in cf_summary.index else 0:,.0f}
"""
)

# Category-level insights
print("CATEGORY-LEVEL INSIGHTS:")
print("-" * 24)
for cat, metrics in category_metrics.items():
    direction = "INFLOW" if metrics["mean"] > 0 else "OUTFLOW"
    print(
        f"   {cat}: Avg Weekly ${metrics['mean']:,.0f} ({direction}) | Volatility: ${metrics['std']:,.0f}"
    )

# 6-Month Projections Detail
print(
    f"""
6-MONTH PROJECTIONS:
--------------------"""
)
for name, proj in projections.items():
    crisis_week = "N/A"
    if (proj < 0).any():
        crisis_week = (proj < 0).idxmax().date()
    print(f"{name}:")
    print(f"  - Ending Balance: ${proj.iloc[-1]:>15,.0f}")
    print(f"  - Minimum Balance: ${proj.min():>14,.0f}")
    print(f"  - Weeks Until Crisis: {crisis_week}")
    print()

print(
    f"""
RECOMMENDATIONS FOR FINANCE TEAM:
---------------------------------
1. Monitor AR collections closely - highest volatility driver
2. Review Netting AP settlement timing for quarterly spikes
3. Consider short-term credit facility as liquidity buffer
4. Ensemble forecast provides more stable predictions than single models
5. Track anomalous weeks ({len(all_anomaly_dates)} detected) for root cause analysis

TECHNICAL NOTES:
----------------
- {len(series)} weeks of historical data used
- {len(forecast_models)} models in ensemble: {list(forecast_models.keys())}
- Cross-validation: {N_CV_SPLITS}-fold expanding window
- Best CV Model: {best_model_name} (MAE: ${best_mae:,.0f})
"""
)

print("=" * 60)
print("  ANALYSIS COMPLETE - Ready for Dashboard & Presentation")
print("=" * 60)

# Save detailed results to CSV
results_df = pd.DataFrame(
    {
        "Week": forecast_6m.index,
        "Ensemble_Forecast": forecast_6m.values,
        "HW_Forecast": (
            forecast_models["HW"].values if "HW" in forecast_models else None
        ),
        "Projected_Balance": projected_balance_6m.values,
    }
)
results_df.to_csv("output/forecast_results_detailed.csv", index=False)
print("\n   -> Detailed results saved: output/forecast_results_detailed.csv")
