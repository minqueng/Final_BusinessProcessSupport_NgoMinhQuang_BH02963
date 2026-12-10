"""
Unit 17: Business Process Support - Assignment 2 (P7, M4, D2)
Upgraded Rossmann Store Sales Forecasting Pipeline (Samsung Electronics Case Study)
Fixes all 4 defects in the template notebook:
  1. Chronological train/validation split (last 42 calendar days) with RMSE, MAE, RMSPE.
  2. Correct CompetitionOpen and PromoOpen feature engineering (no ~24,000-month bug).
  3. Store-specific deduplicated holidays + real Promo/CompetitionOpen schedule on validation.
  4. Consistent Store #2 scope across code, plots, and interpretation.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)


def evaluate_forecast(y_true, y_pred):
    """Calculate RMSE, MAE, and Kaggle Rossmann RMSPE (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmspe = float(np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2)) * 100.0)
    return rmse, mae, rmspe


# ---------------------------------------------------------
# STEP 1 & 2: LOAD AND INSPECT RAW DATASETS
# ---------------------------------------------------------
train_df = pd.read_csv("../input_data/rossmann_store_sales/train.csv", low_memory=False)
store_df = pd.read_csv("../input_data/rossmann_store_sales/store.csv", low_memory=False)

print(f"Raw train shape: {train_df.shape} | Date range: {train_df['Date'].min()} to {train_df['Date'].max()}")
print(f"Raw store shape: {store_df.shape}")

# ---------------------------------------------------------
# STEP 3: DATA CLEANING & FEATURE ENGINEERING (FIXED)
# ---------------------------------------------------------
# Remove closed store days (172,817 rows) and open days with zero sales (54 anomalies)
clean_train = train_df[(train_df["Open"] == 1) & (train_df["Sales"] > 0)].copy()
clean_train.drop(columns=["Open"], inplace=True)
clean_train["Date"] = pd.to_datetime(clean_train["Date"])
clean_train["SalePerCustomer"] = clean_train["Sales"] / clean_train["Customers"]

# Impute CompetitionDistance with median (3 missing rows); avoid overwriting year/month with 0 before subtraction
store_clean = store_df.copy()
store_clean["CompetitionDistance"] = store_clean["CompetitionDistance"].fillna(
    store_clean["CompetitionDistance"].median()
)

df = pd.merge(clean_train, store_clean, how="inner", on="Store")
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
df["DayOfYear"] = df["Date"].dt.dayofyear

# Fix Issue #2: Set CompetitionOpen and PromoOpen to 0 when metadata is missing or in the future
comp_months = 12 * (df["Year"] - df["CompetitionOpenSinceYear"]) + (df["Month"] - df["CompetitionOpenSinceMonth"])
df["CompetitionOpen"] = np.where(df["CompetitionOpenSinceYear"].isna() | (comp_months < 0), 0.0, comp_months)

promo_months = 12 * (df["Year"] - df["Promo2SinceYear"]) + (df["WeekOfYear"] - df["Promo2SinceWeek"]) / 4.0
df["PromoOpen"] = np.where((df["Promo2"] == 0) | df["Promo2SinceYear"].isna() | (promo_months < 0), 0.0, promo_months)

print(f"Clean merged rows: {len(df):,}")
print(f"Fixed CompetitionOpen max: {df['CompetitionOpen'].max():.1f} months | Fixed PromoOpen max: {df['PromoOpen'].max():.1f} months")

# ---------------------------------------------------------
# STEP 4: CHRONOLOGICAL TRAIN/VALIDATION SPLIT FOR STORE #2
# ---------------------------------------------------------
STORE_ID = 2
s2 = df[df["Store"] == STORE_ID].sort_values("Date").reset_index(drop=True)

# Last 42 calendar days (2015-06-20 to 2015-07-31) = 36 open operating days
cutoff_date = pd.Timestamp("2015-06-19")
s2_train = s2[s2["Date"] <= cutoff_date].copy()
s2_val = s2[s2["Date"] > cutoff_date].copy()

print(f"\nStore #{STORE_ID} split -> Train: {len(s2_train)} open days | Validation: {len(s2_val)} open days")

# Fix Issue #3: Deduplicated holidays filtered strictly for Store #2
school_hols = pd.DataFrame({
    "ds": s2.loc[s2["SchoolHoliday"] == 1, "Date"].drop_duplicates(),
    "holiday": "school_holiday"
})
state_hols = pd.DataFrame({
    "ds": s2.loc[s2["StateHoliday"].isin(["a", "b", "c"]), "Date"].drop_duplicates(),
    "holiday": "state_holiday"
})
s2_holidays = pd.concat([state_hols, school_hols], ignore_index=True)
print(f"Deduplicated Store #{STORE_ID} holiday records: {len(s2_holidays)}")

# ---------------------------------------------------------
# STEP 5: BASELINE MODEL - FACEBOOK PROPHET (VALIDATED)
# ---------------------------------------------------------
prophet_train = s2_train[["Date", "Sales", "Promo", "CompetitionOpen"]].rename(columns={"Date": "ds", "Sales": "y"})
prophet_val = s2_val[["Date", "Promo", "CompetitionOpen"]].rename(columns={"Date": "ds"})

model_prophet = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    holidays=s2_holidays,
    changepoint_prior_scale=0.05,
    seasonality_mode="multiplicative",
    interval_width=0.95
)
model_prophet.add_regressor("Promo")
model_prophet.add_regressor("CompetitionOpen")
model_prophet.fit(prophet_train)

val_forecast_prophet = model_prophet.predict(prophet_val)
rmse_p, mae_p, rmspe_p = evaluate_forecast(s2_val["Sales"], val_forecast_prophet["yhat"])

# ---------------------------------------------------------
# STEP 6: BENCHMARK MODELS (HEURISTIC + GBDT + RANDOM FOREST)
# ---------------------------------------------------------
features = [
    "DayOfWeek", "Promo", "SchoolHoliday", "Year", "Month",
    "Day", "WeekOfYear", "DayOfYear", "CompetitionOpen", "PromoOpen"
]

# 6a. Operational Heuristic Baseline (DayOfWeek x Promo historical mean)
dow_promo_map = s2_train.groupby(["DayOfWeek", "Promo"])["Sales"].mean()
y_pred_heur = s2_val.set_index(["DayOfWeek", "Promo"]).index.map(dow_promo_map).values
rmse_h, mae_h, rmspe_h = evaluate_forecast(s2_val["Sales"], y_pred_heur)

# 6b. HistGradientBoostingRegressor (LightGBM-style GBDT in scikit-learn)
hgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4, min_samples_leaf=10, random_state=42)
hgb.fit(s2_train[features], s2_train["Sales"])
y_pred_hgb = hgb.predict(s2_val[features])
rmse_g, mae_g, rmspe_g = evaluate_forecast(s2_val["Sales"], y_pred_hgb)

# 6c. RandomForestRegressor
rf = RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1)
rf.fit(s2_train[features], s2_train["Sales"])
y_pred_rf = rf.predict(s2_val[features])
rmse_r, mae_r, rmspe_r = evaluate_forecast(s2_val["Sales"], y_pred_rf)

# Print verified evaluation table
results = pd.DataFrame([
    {"Model": "Heuristic (DayOfWeek x Promo)", "RMSE (EUR)": rmse_h, "MAE (EUR)": mae_h, "RMSPE (%)": rmspe_h},
    {"Model": "Facebook Prophet (Upgraded)",   "RMSE (EUR)": rmse_p, "MAE (EUR)": mae_p, "RMSPE (%)": rmspe_p},
    {"Model": "HistGradientBoosting (GBDT)",   "RMSE (EUR)": rmse_g, "MAE (EUR)": mae_g, "RMSPE (%)": rmspe_g},
    {"Model": "RandomForestRegressor",         "RMSE (EUR)": rmse_r, "MAE (EUR)": mae_r, "RMSPE (%)": rmspe_r},
])
print("\n=== STORE #2 CHRONOLOGICAL VALIDATION RESULTS (36 OPEN DAYS) ===")
print(results.round(2).to_string(index=False))

# ---------------------------------------------------------
# STEP 7: VISUALIZATION FOR REPORT SECTIONS 3.4 & 3.5
# ---------------------------------------------------------
plt.figure(figsize=(12, 5))
plt.plot(s2_val["Date"], s2_val["Sales"], label="Actual Sales", color="black", marker="o", linewidth=2)
plt.plot(s2_val["Date"], val_forecast_prophet["yhat"], label=f"Prophet (RMSPE={rmspe_p:.2f}%)", linestyle="--", color="tab:blue")
plt.plot(s2_val["Date"], y_pred_rf, label=f"Random Forest (RMSPE={rmspe_r:.2f}%)", linestyle="-.", color="tab:green")
plt.fill_between(s2_val["Date"], val_forecast_prophet["yhat_lower"], val_forecast_prophet["yhat_upper"],
                 color="tab:blue", alpha=0.15, label="Prophet 95% Interval")
plt.title(f"Store #{STORE_ID} Validation Forecast vs Actual Sales (2015-06-20 to 2015-07-31)")
plt.xlabel("Date")
plt.ylabel("Daily Sales (EUR)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/store2_validation_comparison.png", dpi=150)
plt.close()

# Retrain Prophet on full Store #2 data and forecast 42 calendar days with realistic bi-weekly Promo pattern
full_prophet_df = s2[["Date", "Sales", "Promo", "CompetitionOpen"]].rename(columns={"Date": "ds", "Sales": "y"})
final_prophet = Prophet(
    yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
    holidays=s2_holidays, changepoint_prior_scale=0.05, seasonality_mode="multiplicative", interval_width=0.95
)
final_prophet.add_regressor("Promo")
final_prophet.add_regressor("CompetitionOpen")
final_prophet.fit(full_prophet_df)

future = final_prophet.make_future_dataframe(periods=42)
# Remove Sundays because Store #2 is closed on Sundays
future = future[future["ds"].dt.dayofweek != 6].copy()
# Apply known historical Promo for past dates and planned bi-weekly weekday Promo schedule (Mon-Fri on alternate weeks) for future dates
hist_promo = full_prophet_df.set_index("ds")["Promo"].to_dict()
future["Promo"] = future["ds"].apply(
    lambda d: hist_promo[d] if d in hist_promo else (1 if (d.isocalendar().week % 2 == 1 and d.dayofweek < 5) else 0)
)
future["CompetitionOpen"] = 12 * (future["ds"].dt.year - 2007) + (future["ds"].dt.month - 11)

final_forecast = final_prophet.predict(future)
fig1 = final_prophet.plot(final_forecast, xlabel="Date", ylabel="Sales (EUR)")
fig1.savefig("outputs/store2_prophet_42day_forecast.png", dpi=150, bbox_inches="tight")
fig2 = final_prophet.plot_components(final_forecast)
fig2.savefig("outputs/store2_prophet_components.png", dpi=150, bbox_inches="tight")

print("\nSaved charts to outputs/: store2_validation_comparison.png, store2_prophet_42day_forecast.png, store2_prophet_components.png")
print("\nNext 10 forecasted open days (Store #2):")
print(final_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(10).round(2).to_string(index=False))