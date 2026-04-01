# Rossmann Store Sales

Reference notes for the Rossmann Store Sales forecasting project that lives in this template repo. The goal is to predict the daily revenue for every `(Store, Date)` pair in the evaluation period.

## 1. Task Definition

- **Problem**: retail time-series regression.
- **Objective**: estimate the numeric sales value (`Sales`) for each store on each future date.
- **Prediction grain**: one store on one calendar day.

## 2. Dataset Structure

Data ships as three CSVs plus the merged training table:

1. `train.csv` — historical store-day records with the observed target.
   - Core columns: `Store`, `Date`, `Sales`, `Customers`, `Promo`, `StateHoliday`, `SchoolHoliday`.
2. `store.csv` — static metadata for each store.
   - Example fields: `StoreType`, `Assortment`, `CompetitionDistance`, `CompetitionOpenSinceMonth`, `CompetitionOpenSinceYear`, `Promo2` and related scheduling columns.
3. `test.csv` — same schema as `train.csv` but without the `Sales` column (needs prediction).
4. Final modeling table — `train = train.merge(store, on="Store", how="left")`.

`Store` is the foreign key that ties store metadata to daily observations.

## 3. Feature Overview

- **Temporal**: derived from `Date` (day of week, month, year, seasonal flags, weekend indicator).
- **Promotion**: short-term `Promo` and long-term `Promo2`.
- **Holiday**: `StateHoliday`, `SchoolHoliday`.
- **Store characteristics**: type, assortment, competition distance/open date.
- **Lag signals**: previous-day / previous-week sales and rolling windows (e.g., 7-day, 30-day means).

## 4. Machine Learning Formulation

Model the mapping `f(X_t) → y_t`, where:

- `X_t`: concatenated store metadata, calendar features, promotion indicators, and engineered history-based features at time `t`.
- `y_t`: the continuous sales amount for the same `(Store, Date)` pair.

## 5. Model Choice

- **Baseline**: LightGBM Regressor — excels on structured/tabular data, handles missing values, and scales to millions of rows efficiently.
- **Alternatives**: XGBoost, Random Forests, or sequence models (LSTM/Transformers) if you want to leverage explicit temporal ordering.

## 6. Input to the Model

Each feature vector corresponds to a single `(Store, Date)` combination after preprocessing:

1. Raw features: store metadata, promo indicators, holiday flags.
2. Time-derived features: day of week, month, binary weekend indicator, seasonal buckets.
3. Lag features: previous day/week sales, optionally multiple lags to capture recency effects.
4. Rolling aggregates: 7-day and 30-day moving averages (and variants as needed).

## 7. Output of the Model

`y_pred = model.predict(X)` returns the predicted daily sales (a single continuous number) for each row in the input matrix `X`.

## 8. Evaluation Metric

Use Root Mean Squared Percentage Error (RMSPE):

```
RMSPE = sqrt( (1 / n) * Σ [ (y - ŷ) / y ]² )
```

- Measures relative error; mistakes on low-sales days weigh more heavily.
- Lower RMSPE indicates better calibrated forecasts.
