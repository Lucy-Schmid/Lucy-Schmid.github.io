
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Data" / "Lithium_Clean_Master_Dataset.csv"
OUT = ROOT / "Data" / "Lithium_Model_Ready_Dataset.csv"
REPORT = ROOT / "Results" / "preprocessing"
REPORT.mkdir(parents=True, exist_ok=True)

TARGET = "Selected lithium carbonate price (CNY/t)"
JAPAN_IMPORT = "Japan, Import Prices, Yen Basis, Lithium Carbonates, Index, 2020 = 100"

def main():
    df = pd.read_csv(SOURCE)
    df["Month"] = pd.to_datetime(df["Month"])
    df = df.sort_values("Month").drop_duplicates("Month").set_index("Month")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    excluded = {TARGET, "Selected target source",
        "Lithium carbonate price (CNY/metric tonne)",
        "China spot lithium carbonate price (CNY/t) - CSV",
        "China spot price open (CNY/t) - CSV",
        "China spot price high (CNY/t) - CSV",
        "China spot price low (CNY/t) - CSV",
        "China spot price volume (CSV)",
        "China spot price change (%) - CSV", JAPAN_IMPORT,
        "Japan, Inventory - Lithium Batteries",
        "China, Lithium Iron Phosphate Power Battery Sales",
        "Japan, Shipments - Lithium Batteries",
        "Japan, Production - Lithium Batteries",
        "China, Pure Electric Vehicle Sales",
        "China, Lithium Ion Battery Production"}
    candidates = [c for c in df.select_dtypes(include=np.number).columns
                  if c not in excluded and "Japan, Import Prices" not in c]
    features = [c for c in candidates if df[c].notna().sum() >= 50]

    # Predict next month's target price using information available in the
    # current month, with a one-month lag applied to predictors.
    next_price = df[TARGET].shift(-1).dropna()
    X = df[features].shift(1).loc[next_price.index]
    available_rows = X.notna().any(axis=1)
    if not available_rows.any():
        raise ValueError("No predictor observations available after lagging.")
    first_model_month = available_rows[available_rows].index[0]
    X = X.loc[first_model_month:]
    next_price = next_price.loc[X.index]
    usable = X.notna().any(axis=0)
    X = X.loc[:, usable]
    next_price = next_price.loc[X.index]

    ready = X.copy()
    ready.insert(0, "Next-month lithium carbonate price (CNY/t)", next_price)
    ready.insert(0, "Target month", ready.index)
    ready.to_csv(OUT, index=False, date_format="%Y-%m-%d", encoding="utf-8-sig")

    coverage = pd.DataFrame({
        "Feature": X.columns,
        "Nonmissing observations": X.notna().sum().values,
        "Missing observations": X.isna().sum().values,
        "Missing percent": (100 * X.isna().mean()).values
    })
    coverage.to_csv(REPORT / "predictor_coverage_before_imputation.csv", index=False)

    summary = {
        "source_file": str(SOURCE.relative_to(ROOT)),
        "output_file": str(OUT.relative_to(ROOT)),
        "source_rows": int(len(df)),
        "source_start": str(df.index.min().date()),
        "source_end": str(df.index.max().date()),
        "model_ready_rows": int(len(ready)),
        "model_ready_target_month_start": str(ready["Target month"].min().date()),
        "model_ready_target_month_end": str(ready["Target month"].max().date()),
        "predictor_count": int(len(X.columns)),
        "predictors": list(X.columns),
        "lag": "one month",
        "target": "following month's selected lithium carbonate price",
        "imputation": "not performed in preprocessing; median imputation is fitted inside each model pipeline using training folds only",
        "regime_thresholds": "not created here; analysis notebook derives thresholds from training data only"
    }
    (REPORT / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\\nSaved model-ready dataset:", OUT)

if __name__ == "__main__":
    main()
