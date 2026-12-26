import pandas as pd
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
cleaned_file = 'output/cleaned_main_dataset.csv'
weekly_file = 'output/weekly_cashflow_data.csv'
# ==========================================

print("--- STARTING ANOMALY DRILL-DOWN ---")

# 1. Load Data
df_clean = pd.read_csv(cleaned_file, parse_dates=['Pstng Date'], low_memory=False)
df_weekly = pd.read_csv(weekly_file, parse_dates=['Week_Start'], index_col='Week_Start', low_memory=False)

# 2. Define the Anomalous Weeks (From your previous output)
# We recreate the logic briefly to get the exact dates
for cat in ['AR', 'Netting AP']:
    print(f"\nAnalyzing Anomalies for: {cat}")
    series = df_weekly[cat].fillna(0)
    
    # Simple Z-Score logic again to find the dates
    mean = series.mean()
    std = series.std()
    z_scores = (series - mean) / std
    anomalies = series[np.abs(z_scores) > 2.0]
    
    if anomalies.empty:
        print("   No anomalies found.")
        continue
        
    print(f"   Found {len(anomalies)} anomalous weeks. Drilling down...")
    
    # 3. For each anomalous week, find the biggest transactions
    for date, amount in anomalies.items():
        week_start = pd.Timestamp(date)
        week_end = week_start + pd.Timedelta(days=6)
        
        # Filter raw data for this week and category
        mask = (
            (df_clean['Pstng Date'] >= week_start) & 
            (df_clean['Pstng Date'] <= week_end) & 
            (df_clean['Category'] == cat)
        )
        transactions = df_clean[mask]
        
        # Sort by absolute amount to find the driver
        top_tx = transactions.reindex(
            transactions['Amount in USD'].abs().sort_values(ascending=False).index
        ).head(3)
        
        print(f"\n   [Week of {week_start.date()}] Total Deviation: ${amount:,.0f}")
        print("      Top 3 Driver Transactions:")
        for idx, row in top_tx.iterrows():
            print(f"      - ${row['Amount in USD']:,.0f} | Entity: {row['Name']} | Text: {row['Document Header Text']}")

print("\n--- DRILL-DOWN COMPLETE ---")