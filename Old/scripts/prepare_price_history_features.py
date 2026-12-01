from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'Data' / 'Lithium_Clean_Master_Dataset.csv'
OUT = ROOT / 'Data' / 'Lithium_Price_History_Model_Ready_Dataset.csv'
BASELINE = ROOT / 'Data' / 'Lithium_Model_Ready_Dataset.csv'
REPORT_DIR = ROOT / 'Results' / 'preprocessing'
REPORT_DIR.mkdir(parents=True, exist_ok=True)
TARGET = 'Selected lithium carbonate price (CNY/t)'


def main():
    df = pd.read_csv(SOURCE, parse_dates=['Month'])
    df = df.sort_values('Month').drop_duplicates('Month').set_index('Month')
    price = pd.to_numeric(df[TARGET], errors='coerce').asfreq('MS')

    # At prediction month t, use only prices observed at or before t to predict t+1.
    features = pd.DataFrame(index=price.index)
    features['Price at prediction month (CNY/t)'] = price
    for lag in [1, 2, 3, 6, 12]:
        features[f'Lithium price {lag}-month lag (CNY/t)'] = price.shift(lag)
    for window in [3, 6, 12]:
        features[f'{window}-month moving average (CNY/t)'] = price.rolling(window, min_periods=window).mean()
    for period in [1, 3, 12]:
        features[f'{period}-month price change (%)'] = price.pct_change(periods=period) * 100
    for window in [6, 12]:
        features[f'{window}-month rolling volatility (CNY/t)'] = price.rolling(window, min_periods=window).std()

    # Shift the target back one row so each feature row at t maps to the target at t+1.
    target_next = price.shift(-1).rename('Next-month lithium carbonate price (CNY/t)')
    ready = features.join(target_next).dropna()
    ready.insert(0, 'Target month', ready.index + pd.offsets.MonthBegin(1))
    ready = ready.reset_index(drop=True)
    ready.to_csv(OUT, index=False, date_format='%Y-%m-%d', encoding='utf-8-sig')

    baseline = pd.read_csv(BASELINE, parse_dates=['Target month'])
    comparison = pd.DataFrame([
        {
            'Dataset': 'Existing market-fundamentals dataset',
            'Samples': int(len(baseline)),
            'Features': int(baseline.shape[1] - 2),
            'First target month': baseline['Target month'].min().date().isoformat(),
            'Last target month': baseline['Target month'].max().date().isoformat(),
            'Feature approach': 'Lagged external market and macroeconomic variables'
        },
        {
            'Dataset': 'Historical price-derived dataset',
            'Samples': int(len(ready)),
            'Features': int(ready.shape[1] - 2),
            'First target month': ready['Target month'].min().date().isoformat(),
            'Last target month': ready['Target month'].max().date().isoformat(),
            'Feature approach': 'Price level, lags, moving averages, momentum, and rolling volatility'
        }
    ])
    comparison.to_csv(REPORT_DIR / 'dataset_sample_comparison.csv', index=False)

    feature_coverage = pd.DataFrame({
        'Feature': features.columns,
        'Nonmissing observations before complete-case trim': features.notna().sum().values,
        'Missing observations before complete-case trim': features.isna().sum().values,
        'Missing percent before complete-case trim': (features.isna().mean() * 100).values
    })
    feature_coverage.to_csv(REPORT_DIR / 'price_history_feature_coverage.csv', index=False)

    summary = {
        'source_rows': int(len(df)),
        'price_history_start': str(price.dropna().index.min().date()),
        'price_history_end': str(price.dropna().index.max().date()),
        'historical_price_model_samples': int(len(ready)),
        'historical_price_model_features': int(ready.shape[1] - 2),
        'target_month_start': str(ready['Target month'].min().date()),
        'target_month_end': str(ready['Target month'].max().date()),
        'existing_fundamentals_samples': int(len(baseline)),
        'existing_fundamentals_features': int(baseline.shape[1] - 2),
        'output_file': str(OUT.relative_to(ROOT)),
        'alignment': 'Features at month t use only price information available through month t and predict the selected lithium carbonate price at month t+1.',
        'missing_data': 'Initial rows without sufficient lookback for all lag/rolling features are excluded; no synthetic observations or imputed historical prices are created.'
    }
    (REPORT_DIR / 'price_history_preprocessing_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print('\nDataset comparison:')
    print(comparison.to_string(index=False))
    print(f'\nSaved: {OUT}')

if __name__ == '__main__':
    main()
