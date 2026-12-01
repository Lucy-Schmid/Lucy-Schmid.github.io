from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
weekly = pd.read_csv(ROOT/"Data"/"Lithium_Carbonate_Weekly_Refinitiv.csv", parse_dates=["Observation date"])
monthly = pd.read_excel(ROOT/"Data"/"Lithium_Clean_Master_Dataset.xlsx", sheet_name="Main Monthly", parse_dates=["Month"])

# Exclude target aliases, duplicate aliases, and the Japan import-price index.
exclude = {
    "Month", "Selected lithium carbonate price (CNY/t)", "Selected target source",
    "Lithium carbonate price (CNY/metric tonne)",
    "China spot lithium carbonate price (CNY/t) - CSV",
    "Japan, Import Prices, Yen Basis, Lithium Carbonates, Index, 2020 = 100",
    "China spot price open (CNY/t) - CSV", "China spot price high (CNY/t) - CSV",
    "China spot price low (CNY/t) - CSV", "China spot price volume (CSV)",
    "China spot price change (%) - CSV", "Japan, Inventory - Lithium Batteries",
    "China, Lithium Iron Phosphate Power Battery Sales", "Japan, Shipments - Lithium Batteries",
    "Japan, Production - Lithium Batteries", "China, Pure Electric Vehicle Sales",
    "China, Lithium Ion Battery Production"
}
monthly_cols = [c for c in monthly.columns if c not in exclude and pd.api.types.is_numeric_dtype(monthly[c])]
mf = monthly[["Month"]+monthly_cols].copy().sort_values("Month")
# Conservative publication convention: month M's value is not available until month M+1.
mf["Feature available date"] = mf["Month"] + pd.offsets.MonthBegin(1)
mf = mf.drop(columns="Month").sort_values("Feature available date")

w = weekly.sort_values("Observation date").drop_duplicates("Observation date").reset_index(drop=True)
p = w["Lithium carbonate price (CNY/t)"]
wf = pd.DataFrame({"Target observation date": w["Observation date"],
                   "Current lithium carbonate price (CNY/t)": p})
for lag in [1,2,3,4,8,13,26]:
    wf[f"Price {lag}-week lag (CNY/t)"] = p.shift(lag)
for win in [4,13,26]:
    wf[f"{win}-week moving average (CNY/t)"] = p.rolling(win).mean()
for win in [1,4,13,26]:
    wf[f"{win}-week price change (%)"] = p.pct_change(win)*100
for win in [4,13,26]:
    wf[f"{win}-week rolling volatility (CNY/t)"] = p.rolling(win).std()
wf["Next-week lithium carbonate price (CNY/t)"] = p.shift(-1)

merged = pd.merge_asof(wf.sort_values("Target observation date"), mf,
                       left_on="Target observation date", right_on="Feature available date",
                       direction="backward").drop(columns="Feature available date")
# Require the full 26-week price history and a next-week target.
merged = merged.dropna(subset=["Price 26-week lag (CNY/t)",
                               "Next-week lithium carbonate price (CNY/t)"]).reset_index(drop=True)
merged.to_csv(ROOT/"Data"/"Lithium_Weekly_Features_Model_Ready_Dataset.csv", index=False)
summary = {
    "raw_weekly_observations": int(len(w)),
    "model_ready_observations": int(len(merged)),
    "weekly_price_features": 18,
    "monthly_fundamental_features": len(monthly_cols),
    "total_predictors": int(merged.shape[1]-2),
    "first_target_date": str(merged["Target observation date"].min().date()),
    "last_target_date": str(merged["Target observation date"].max().date()),
    "monthly_alignment": "A monthly observation labeled month M is available from the first day of M+1. This is a conservative one-month lag; exact release dates are not available in the master file."
}
(ROOT/"Results"/"weekly_features_preprocessing_summary.json").write_text(json.dumps(summary, indent=2))
coverage = pd.DataFrame({"Feature": merged.columns[1:-1],
                         "Nonmissing": merged.iloc[:,1:-1].notna().sum().values,
                         "Missing_pct": (merged.iloc[:,1:-1].isna().mean().values*100).round(1)})
coverage.to_csv(ROOT/"Results"/"weekly_features_coverage.csv", index=False)
print(json.dumps(summary, indent=2))
