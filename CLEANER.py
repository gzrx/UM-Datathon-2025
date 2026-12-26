import pandas as pd
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
input_file = 'data/Datathon Dataset_Data - Main.csv'
linkage_file = 'data/Datathon Dataset_Others - Category Linkage.csv'
output_file = 'output/cleaned_main_dataset.csv'
# ==========================================

def load_data(path):
    try:
        # low_memory=False avoids DtypeWarnings by processing the file in one go
        return pd.read_csv(path, encoding='utf-8', low_memory=False)
    except:
        return pd.read_csv(path, encoding='latin1', low_memory=False)

print("--- STARTING FINAL CLEANING PIPELINE (V2) ---\n")

# 1. LOAD DATA
df = load_data(input_file)
df_link = load_data(linkage_file)
print(f"Loaded {len(df)} rows.")

# 2. FIX CATEGORY TYPOS & CASE MISMATCHES
print("\n[1/6] Fixing Category Typos & Case Mismatches...")
typo_map = {
    'Non Netting AP': 'Non-Netting AP',
    'Non Netting AR': 'Non-Netting AR',
    'Dividend payout': 'Dividend Payout'  # FIX: Capitalize 'P' to match Linkage file
}
df['Category'] = df['Category'].replace(typo_map)

# 3. HANDLE "Other" CATEGORY
print("[2/6] Mapping 'Other' categories based on cash flow direction...")
mask_other = df['Category'] == 'Other'
# Ensure strictly numeric for comparison
amt_numeric = pd.to_numeric(df['Amount in doc. curr.'], errors='coerce').fillna(0)

mask_outflow = amt_numeric < 0
mask_inflow = amt_numeric >= 0

df.loc[mask_other & mask_outflow, 'Category'] = 'Netting AP - Others'
df.loc[mask_other & mask_inflow, 'Category'] = 'Other receipt'

# 4. RESTORE CATEGORY INDEX (Re-Merge)
print("[3/6] Re-linking Category Index...")
if 'Category Index' in df.columns:
    df = df.drop(columns=['Category Index'])

# Prepare Linkage Table
link_cols = ['Category Names', 'ID'] 
df_link_clean = df_link[link_cols].rename(columns={'Category Names': 'Category', 'ID': 'Category Index'})

# Merge
df = df.merge(df_link_clean, on='Category', how='left')

# Check for any remaining missing indices
missing_cats = df[df['Category Index'].isna()]['Category'].unique()
if len(missing_cats) > 0:
    print(f"   [!] CRITICAL: Still missing indices for: {missing_cats}")
else:
    print("   SUCCESS: All categories mapped.")

# 5. RECALCULATE USD AMOUNTS & FORMATTING
print("[4/6] Final Polish (Math & Types)...")
# Force numeric types
cols_to_numeric = ['Amount in doc. curr.', 'Rate (USD)', 'Amt in loc.cur.']
for col in cols_to_numeric:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Fix USD Calculation
df['Amount in USD'] = df['Amount in doc. curr.'] / df['Rate (USD)']

# Standardize Dates
date_cols = ['Pstng Date', 'Doc..Date']
for col in date_cols:
    df[col] = pd.to_datetime(df[col], format='%Y-%m-%d', errors='coerce').dt.strftime('%Y-%m-%d')

# Force String columns to avoid future DtypeWarnings
str_cols = ['Document Header Text', 'Offst.acct', 'Assignment', 'Reference']
for col in str_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).replace('nan', '')
        

def fix_mojibake(text):
    """
    Attempts to fix text that looks like UTF-8 decoded as Latin-1.
    """
    if not isinstance(text, str): 
        return text
    try:
        fixed = text.encode('latin1').decode('utf-8')
        return fixed if fixed != text else text
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text

# 6. DROP REDUNDANT COLUMNS
# Based on validator report: File Month is constant, others are empty.
cols_to_drop = ['File Month', 'Cost Ctr', 'WBS element', 'Ref.key (header) 1', 'Clrng doc.']
existing_drop = [c for c in cols_to_drop if c in df.columns]

if existing_drop:
    df.drop(columns=existing_drop, inplace=True)
    print(f"[5/6] Dropped redundant columns: {existing_drop}")

# 7. SANITIZE TEXT (Handling U+3000 and Whitespace)
print("[6/6] Sanitizing text...")
str_cols = df.select_dtypes(include=['object']).columns

for col in str_cols:
    # This .strip() automatically removes standard spaces AND the Korean '\u3000'
    df[col] = df[col].astype(str).str.strip().replace('nan', np.nan)
    
    # Attempt Mojibake fix on Header Text (just in case)
    if col == 'Document Header Text':
        df[col] = df[col].apply(fix_mojibake)

# 8. EXPORT
df.to_csv(output_file, index=False)
print(f"\n--- CLEANING COMPLETE ---")
print(f"File saved as: {output_file}")