"""
Unit 17: Business Process Support - Assignment 2 (D2 Resubmission Upgrade)
Multi-Model Sales Revenue Forecasting for Samsung Electronics Manufacturing Supply Chain
Validated on Rossmann Store Sales (Store #2, Chronological 42-Calendar-Day Holdout = 36 Open Days)

Models Compared (All 5 Requested by Assessor ToanNV57):
  1. Facebook Prophet (Baseline)
  2. StatsForecast (AutoARIMA with Promo exogenous regressor)
  3. XGBoost (XGBRegressor)
  4. LightGBM (LGBMRegressor)
  5. LSTM (PyTorch 2-Layer Deep Learning Sequence Model)

Outputs Generated Automatically:
  - Terminal comparison table (RMSE, MAE, RMSPE %, Train Time) + Best Model selection
  - outputs/d2_model_comparison.csv
  - outputs/d2_all_models_validation.png       (Validation curves: Actual vs all 5 models)
  - outputs/d2_metrics_comparison.png          (Bar charts: RMSE, MAE, RMSPE % across all 5 models)
  - outputs/d2_best_model_42day_revenue.png    (42-day revenue forecast by best model + Promo shading)
  - outputs/d2_feature_importance.png          (XGBoost vs LightGBM top revenue drivers)
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from prophet import Prophet
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)


def evaluate_forecast(y_true, y_pred):
    """Calculate RMSE (EUR), MAE (EUR), and Rossmann RMSPE (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmspe = float(np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2)) * 100.0)
    return rmse, mae, rmspe


# ==============================================================================
# 1. LOAD, CLEAN & ENGINEER FEATURES (SAMSUNG MANUFACTURING / ROSSMANN DATASET)
# ==============================================================================
train_path = "../input_data/rossmann_store_sales/train.csv"
store_path = "../input_data/rossmann_store_sales/store.csv"

# Fallback if script is run from repo root instead of asm2/
if not os.path.exists(train_path):
    train_path = "input_data/rossmann_store_sales/train.csv"
    store_path = "input_data/rossmann_store_sales/store.csv"

train_df = pd.read_csv(train_path, low_memory=False)
store_df = pd.read_csv(store_path, low_memory=False)

# Remove closed days (172,817) and anomalous open zero-sales days (54) -> 844,338 clean records
clean_train = train_df[(train_df["Open"] == 1) & (train_df["Sales"] > 0)].copy()
clean_train.drop(columns=["Open"], inplace=True)
clean_train["Date"] = pd.to_datetime(clean_train["Date"])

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
df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype(int)
df["IsMonthStart"] = df["Date"].dt.is_month_start.astype(int)

# Fixed CompetitionOpen & PromoOpen (bounded at 0 when missing or in future)
comp_months = 12 * (df["Year"] - df["CompetitionOpenSinceYear"]) + (df["Month"] - df["CompetitionOpenSinceMonth"])
df["CompetitionOpen"] = np.where(df["CompetitionOpenSinceYear"].isna() | (comp_months < 0), 0.0, comp_months)

promo_months = 12 * (df["Year"] - df["Promo2SinceYear"]) + (df["WeekOfYear"] - df["Promo2SinceWeek"]) / 4.0
df["PromoOpen"] = np.where((df["Promo2"] == 0) | df["Promo2SinceYear"].isna() | (promo_months < 0), 0.0, promo_months)

# Focus on Store #2 (784 clean open days) with strict chronological 42-calendar-day holdout
STORE_ID = 2
s2 = df[df["Store"] == STORE_ID].sort_values("Date").reset_index(drop=True)

cutoff_date = pd.Timestamp("2015-06-19")
s2_train = s2[s2["Date"] <= cutoff_date].copy().reset_index(drop=True)
s2_val = s2[s2["Date"] > cutoff_date].copy().reset_index(drop=True)
y_val_actual = s2_val["Sales"].values.astype(float)

print(f"Store #{STORE_ID} Chronological Split -> Train: {len(s2_train)} open days | Validation: {len(s2_val)} open days")
print(f"Validation window: {s2_val['Date'].min().date()} to {s2_val['Date'].max().date()} (Actual Total Revenue: {y_val_actual.sum():,.2f} EUR)")

# Deduplicated Store #2 holidays
school_hols = pd.DataFrame({"ds": s2.loc[s2["SchoolHoliday"] == 1, "Date"].drop_duplicates(), "holiday": "school_holiday"})
state_hols = pd.DataFrame({"ds": s2.loc[s2["StateHoliday"].isin(["a", "b", "c"]), "Date"].drop_duplicates(), "holiday": "state_holiday"})
s2_holidays = pd.concat([state_hols, school_hols], ignore_index=True)

features = [
    "DayOfWeek", "Promo", "SchoolHoliday", "Year", "Month",
    "Day", "WeekOfYear", "DayOfYear", "IsMonthEnd", "IsMonthStart",
    "CompetitionOpen", "PromoOpen"
]

results_list = []
val_predictions = {}


# ==============================================================================
# 2. MODEL 1: FACEBOOK PROPHET (BASELINE)
# ==============================================================================
t0 = time.time()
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

pred_prophet = model_prophet.predict(prophet_val)["yhat"].values
t_prophet = time.time() - t0
rmse, mae, rmspe = evaluate_forecast(y_val_actual, pred_prophet)
val_predictions["Facebook Prophet"] = pred_prophet
results_list.append({"Model": "Facebook Prophet (Baseline)", "RMSE (EUR)": rmse, "MAE (EUR)": mae, "RMSPE (%)": rmspe, "Train Time (s)": t_prophet})


# ==============================================================================
# 3. MODEL 2: STATSFORECAST (AUTOARIMA WITH PROMO EXOGENOUS REGRESSOR)
# ==============================================================================
t0 = time.time()
sf_train_df = pd.DataFrame({
    "unique_id": "Store_2",
    "ds": np.arange(1, len(s2_train) + 1),
    "y": s2_train["Sales"].values.astype(float),
    "Promo": s2_train["Promo"].values.astype(float),
})
sf_val_x = pd.DataFrame({
    "unique_id": "Store_2",
    "ds": np.arange(len(s2_train) + 1, len(s2_train) + len(s2_val) + 1),
    "Promo": s2_val["Promo"].values.astype(float),
})

sf = StatsForecast(models=[AutoARIMA(season_length=6)], freq=1, n_jobs=1)
sf_forecast_df = sf.forecast(df=sf_train_df, h=len(s2_val), X_df=sf_val_x)
pred_sf = sf_forecast_df["AutoARIMA"].values.astype(float)
t_sf = time.time() - t0
rmse, mae, rmspe = evaluate_forecast(y_val_actual, pred_sf)
val_predictions["StatsForecast (AutoARIMA)"] = pred_sf
results_list.append({"Model": "StatsForecast (AutoARIMA)", "RMSE (EUR)": rmse, "MAE (EUR)": mae, "RMSPE (%)": rmspe, "Train Time (s)": t_sf})


# ==============================================================================
# 4. MODEL 3: XGBOOST (XGBREGRESSOR ON LOG-TRANSFORMED SALES)
# ==============================================================================
t0 = time.time()
model_xgb = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.5,
    random_state=42,
    verbosity=0
)
# Train on log1p(Sales) to align MSE loss closely with RMSPE
model_xgb.fit(s2_train[features], np.log1p(s2_train["Sales"].values))
pred_xgb = np.expm1(model_xgb.predict(s2_val[features]))
t_xgb = time.time() - t0
rmse, mae, rmspe = evaluate_forecast(y_val_actual, pred_xgb)
val_predictions["XGBoost"] = pred_xgb
results_list.append({"Model": "XGBoost (XGBRegressor)", "RMSE (EUR)": rmse, "MAE (EUR)": mae, "RMSPE (%)": rmspe, "Train Time (s)": t_xgb})


# ==============================================================================
# 5. MODEL 4: LIGHTGBM (LGBMREGRESSOR ON LOG-TRANSFORMED SALES)
# ==============================================================================
t0 = time.time()
model_lgbm = LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=23,
    max_depth=6,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1
)
model_lgbm.fit(s2_train[features], np.log1p(s2_train["Sales"].values))
pred_lgbm = np.expm1(model_lgbm.predict(s2_val[features]))
t_lgbm = time.time() - t0
rmse, mae, rmspe = evaluate_forecast(y_val_actual, pred_lgbm)
val_predictions["LightGBM"] = pred_lgbm
results_list.append({"Model": "LightGBM (LGBMRegressor)", "RMSE (EUR)": rmse, "MAE (EUR)": mae, "RMSPE (%)": rmspe, "Train Time (s)": t_lgbm})


# ==============================================================================
# 6. MODEL 5: DEEP LEARNING LSTM (PYTORCH 2-LAYER SEQUENCE MODEL)
# ==============================================================================
t0 = time.time()
torch.manual_seed(42)
np.random.seed(42)

lstm_cols = ["Sales", "DayOfWeek", "Promo", "SchoolHoliday", "Month", "Day", "WeekOfYear", "IsMonthEnd"]
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

train_len = len(s2_train)
full_x = s2[lstm_cols].values.astype(float)
full_y = s2[["Sales"]].values.astype(float)

# Fit scalers strictly on training split to prevent data leakage
scaler_x.fit(full_x[:train_len])
scaler_y.fit(full_y[:train_len])

scaled_x = scaler_x.transform(full_x)
scaled_y = scaler_y.transform(full_y)

SEQ_LEN = 12  # 2 open weeks lookback window
X_seq, y_seq, idx_target = [], [], []
for i in range(SEQ_LEN, len(s2)):
    past_window = scaled_x[i - SEQ_LEN:i].copy()
    curr_known = scaled_x[i].copy()
    curr_known[0] = 0.0  # Mask current day's Sales target (zero leakage)
    X_seq.append(np.vstack([past_window, curr_known]))
    y_seq.append(scaled_y[i, 0])
    idx_target.append(i)

X_seq = np.array(X_seq, dtype=np.float32)
y_seq = np.array(y_seq, dtype=np.float32)
idx_target = np.array(idx_target)

tr_mask = idx_target < train_len
va_mask = idx_target >= train_len

X_tr_t = torch.tensor(X_seq[tr_mask])
y_tr_t = torch.tensor(y_seq[tr_mask]).unsqueeze(1)
X_va_t = torch.tensor(X_seq[va_mask])


class SalesLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=48, num_layers=2, dropout=0.15):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 24),
            nn.ReLU(),
            nn.Linear(24, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


model_lstm = SalesLSTM(input_size=len(lstm_cols))
optimizer = torch.optim.Adam(model_lstm.parameters(), lr=0.005)
criterion = nn.MSELoss()

model_lstm.train()
for epoch in range(180):
    optimizer.zero_grad()
    out = model_lstm(X_tr_t)
    loss = criterion(out, y_tr_t)
    loss.backward()
    optimizer.step()

model_lstm.eval()
with torch.no_grad():
    pred_lstm_scaled = model_lstm(X_va_t).numpy()
pred_lstm = scaler_y.inverse_transform(pred_lstm_scaled).ravel()
t_lstm = time.time() - t0
rmse, mae, rmspe = evaluate_forecast(y_val_actual, pred_lstm)
val_predictions["LSTM (PyTorch)"] = pred_lstm
results_list.append({"Model": "LSTM (PyTorch 2-Layer)", "RMSE (EUR)": rmse, "MAE (EUR)": mae, "RMSPE (%)": rmspe, "Train Time (s)": t_lstm})


# ==============================================================================
# 7. PRINT & SAVE VERIFIED COMPARISON TABLE + SELECT BEST ALGORITHM
# ==============================================================================
results_df = pd.DataFrame(results_list).sort_values("RMSPE (%)").reset_index(drop=True)
results_df.to_csv("outputs/d2_model_comparison.csv", index=False)

best_row = results_df.iloc[0]
best_model_name = best_row["Model"]

print("\n" + "=" * 82)
print("  D2 MULTI-MODEL COMPARISON — STORE #2 CHRONOLOGICAL VALIDATION (36 OPEN DAYS)")
print("=" * 82)
print(results_df.round(2).to_string(index=False))
print("=" * 82)
print(f"BEST MODEL SELECTED BY RMSPE: {best_model_name} (RMSPE={best_row['RMSPE (%)']:.2f}%, RMSE={best_row['RMSE (EUR)']:.2f} EUR)")

# Calculate Prophet improvement summary
prophet_row = results_df[results_df["Model"].str.contains("Prophet")].iloc[0]
rmse_imp = (prophet_row["RMSE (EUR)"] - best_row["RMSE (EUR)"]) / prophet_row["RMSE (EUR)"] * 100.0
rmspe_imp = prophet_row["RMSPE (%)"] - best_row["RMSPE (%)"]
print(f"Improvement over Facebook Prophet: -{rmse_imp:.2f}% RMSE | -{rmspe_imp:.2f} percentage points RMSPE")


# ==============================================================================
# 8. RETRAIN BEST TREE MODEL (OR TOP PERFORMER) ON FULL DATA FOR 42-DAY REVENUE
# ==============================================================================
future_dates = pd.date_range(start="2015-08-01", periods=42, freq="D")
future_df = pd.DataFrame({"Date": future_dates})
future_df["DayOfWeek"] = future_df["Date"].dt.dayofweek + 1  # Rossmann uses 1=Mon .. 7=Sun
# Store #2 is closed on Sundays (DayOfWeek == 7)
future_open = future_df[future_df["DayOfWeek"] != 7].copy().reset_index(drop=True)
future_open["Year"] = future_open["Date"].dt.year
future_open["Month"] = future_open["Date"].dt.month
future_open["Day"] = future_open["Date"].dt.day
future_open["WeekOfYear"] = future_open["Date"].dt.isocalendar().week.astype(int)
future_open["DayOfYear"] = future_open["Date"].dt.dayofyear
future_open["IsMonthEnd"] = future_open["Date"].dt.is_month_end.astype(int)
future_open["IsMonthStart"] = future_open["Date"].dt.is_month_start.astype(int)
# Realistic bi-weekly Mon-Fri Promo schedule matching Rossmann historical cadence
future_open["Promo"] = future_open.apply(lambda r: 1 if (r["WeekOfYear"] % 2 == 1 and r["DayOfWeek"] <= 5) else 0, axis=1)
future_open["SchoolHoliday"] = future_open["Month"].apply(lambda m: 1 if m == 8 else 0)
future_open["CompetitionOpen"] = 12 * (future_open["Year"] - 2007) + (future_open["Month"] - 11)
future_open["PromoOpen"] = 12 * (future_open["Year"] - 2010) + (future_open["WeekOfYear"] - 13) / 4.0

if "LightGBM" in best_model_name:
    final_best = LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=23, max_depth=6,
        min_child_samples=10, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
    )
    final_best.fit(s2[features], np.log1p(s2["Sales"].values))
    future_open["Predicted_Sales"] = np.expm1(final_best.predict(future_open[features]))
else:
    final_best = XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.5, random_state=42, verbosity=0
    )
    final_best.fit(s2[features], np.log1p(s2["Sales"].values))
    future_open["Predicted_Sales"] = np.expm1(final_best.predict(future_open[features]))

tot_42_rev = future_open["Predicted_Sales"].sum()
promo_avg = future_open.loc[future_open["Promo"] == 1, "Predicted_Sales"].mean()
nonpromo_avg = future_open.loc[future_open["Promo"] == 0, "Predicted_Sales"].mean()
peak_row = future_open.loc[future_open["Predicted_Sales"].idxmax()]
low_row = future_open.loc[future_open["Predicted_Sales"].idxmin()]

print("\n=== 42-DAY FUTURE SALES REVENUE FORECAST (BEST MODEL) ===")
print(f"Forecast Window: {future_open['Date'].min().date()} to {future_open['Date'].max().date()} ({len(future_open)} open days)")
print(f"Total Forecasted Revenue (Store #2): {tot_42_rev:,.2f} EUR")
print(f"Average Promo Day Revenue:           {promo_avg:,.2f} EUR ({(future_open['Promo']==1).sum()} days)")
print(f"Average Non-Promo Day Revenue:       {nonpromo_avg:,.2f} EUR ({(future_open['Promo']==0).sum()} days)")
print(f"Forecasted Promo Lift:               +{(promo_avg - nonpromo_avg)/nonpromo_avg*100:.2f}%")
print(f"Peak Forecast Day:                   {peak_row['Date'].date()} (DayOfWeek={int(peak_row['DayOfWeek'])}, Promo={int(peak_row['Promo'])}) -> {peak_row['Predicted_Sales']:,.2f} EUR")
print(f"Lowest Forecast Day:                 {low_row['Date'].date()} (DayOfWeek={int(low_row['DayOfWeek'])}, Promo={int(low_row['Promo'])}) -> {low_row['Predicted_Sales']:,.2f} EUR")


# ==============================================================================
# 9. EXPORT 4 HIGH-RESOLUTION CHARTS FOR REPORT SECTION 3.6 (D2)
# ==============================================================================
# Chart 1: Validation Time-Series Curves (Actual vs All 5 Models)
plt.figure(figsize=(13.5, 5.8), dpi=180)
plt.plot(s2_val["Date"], y_val_actual, label="Actual Sales", color="black", marker="o", linewidth=2.3, markersize=4.5, zorder=5)
styles = {
    "Facebook Prophet": ("#64748B", "--", 1.6),
    "StatsForecast (AutoARIMA)": ("#D97706", ":", 1.8),
    "LSTM (PyTorch)": ("#7C3AED", "-.", 1.8),
    "XGBoost": ("#1D4ED8", "-", 1.9),
    "LightGBM": ("#15803D", "-", 1.9),
}
for name, preds in val_predictions.items():
    col, ls, lw = styles[name]
    _, _, r_pct = evaluate_forecast(y_val_actual, preds)
    plt.plot(s2_val["Date"], preds, label=f"{name} (RMSPE={r_pct:.2f}%)", color=col, linestyle=ls, linewidth=lw, alpha=0.92)

plt.title("Store #2 Chronological Validation: Actual Sales vs. Prophet, StatsForecast, LSTM, XGBoost & LightGBM", fontsize=12, fontweight="bold", color="#1B365D")
plt.xlabel("Validation Date (2015-06-20 to 2015-07-31)", fontsize=10, fontweight="bold")
plt.ylabel("Daily Sales Revenue (EUR)", fontsize=10, fontweight="bold")
plt.legend(loc="upper right", ncol=2, fontsize=9, frameon=True)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/d2_all_models_validation.png", dpi=180)
plt.close()

# Chart 2: Side-by-Side Metrics Bar Comparison (RMSE, MAE, RMSPE %)
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=180)
short_names = [m.split(" (")[0] for m in results_df["Model"]]
bar_colors = ["#15803D" if i == 0 else ("#B91C1C" if "Prophet" in m else "#2C5E8A") for i, m in enumerate(results_df["Model"])]

for ax, col_name, title_txt in zip(
    axes,
    ["RMSE (EUR)", "MAE (EUR)", "RMSPE (%)"],
    ["RMSE (EUR) — Lower is Better", "MAE (EUR) — Lower is Better", "RMSPE (%) — Primary Kaggle Metric"]
):
    vals = results_df[col_name].values
    bars = ax.bar(short_names, vals, color=bar_colors, width=0.58, zorder=3)
    ax.set_title(title_txt, fontsize=10.5, fontweight="bold", color="#1B365D")
    ax.tick_params(axis="x", rotation=22, labelsize=9)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(bars, vals):
        fmt = f"{v:.2f}%" if "%" in col_name else f"{v:.1f}"
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.025, fmt, ha="center", va="bottom", fontsize=9, fontweight="bold")

fig.suptitle("Multi-Model Error Comparison on Store #2 (Green = Best Model | Red = Prophet Baseline)", fontsize=12.5, fontweight="bold", color="#1B365D", y=1.02)
plt.tight_layout()
plt.savefig("outputs/d2_metrics_comparison.png", dpi=180, bbox_inches="tight")
plt.close()

# Chart 3: Best Model 42-Day Future Sales Revenue Forecast (Promo vs Non-Promo)
plt.figure(figsize=(13, 5.2), dpi=180)
bar_cols_42 = ["#15803D" if p == 1 else "#64748B" for p in future_open["Promo"]]
plt.bar(future_open["Date"], future_open["Predicted_Sales"], color=bar_cols_42, width=0.72, alpha=0.88, zorder=3)
plt.plot(future_open["Date"], future_open["Predicted_Sales"], color="#1B365D", marker="o", linewidth=1.6, markersize=3.8, zorder=4)
plt.axhline(promo_avg, color="#15803D", linestyle="--", linewidth=1.3, label=f"Avg Promo Day ({promo_avg:,.0f} EUR)")
plt.axhline(nonpromo_avg, color="#475569", linestyle=":", linewidth=1.3, label=f"Avg Non-Promo Day ({nonpromo_avg:,.0f} EUR)")
plt.title(f"42-Day Sales Revenue Forecast Using Best Algorithm ({best_model_name}) — Total: {tot_42_rev:,.0f} EUR", fontsize=11.5, fontweight="bold", color="#1B365D")
plt.xlabel("Forecast Date (Green Bars = Active Promo Days | Grey Bars = Non-Promo Days)", fontsize=10, fontweight="bold")
plt.ylabel("Predicted Daily Sales Revenue (EUR)", fontsize=10, fontweight="bold")
plt.legend(loc="upper right", fontsize=9.5)
plt.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
plt.tight_layout()
plt.savefig("outputs/d2_best_model_42day_revenue.png", dpi=180)
plt.close()

# Chart 4: Feature Importance Comparison (XGBoost vs LightGBM)
xgb_imp = pd.Series(model_xgb.feature_importances_, index=features)
xgb_imp = (xgb_imp / xgb_imp.sum() * 100.0).sort_values(ascending=True)

lgb_imp = pd.Series(model_lgbm.feature_importances_, index=features)
lgb_imp = (lgb_imp / lgb_imp.sum() * 100.0).reindex(xgb_imp.index)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=180)
xgb_imp.plot(kind="barh", ax=ax1, color="#1D4ED8", zorder=3)
ax1.set_title("XGBoost Feature Importance (%)", fontsize=11, fontweight="bold", color="#1B365D")
ax1.set_xlabel("Relative Importance (%)")
ax1.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)

lgb_imp.sort_values(ascending=True).plot(kind="barh", ax=ax2, color="#15803D", zorder=3)
ax2.set_title("LightGBM Feature Importance (%)", fontsize=11, fontweight="bold", color="#1B365D")
ax2.set_xlabel("Relative Split Importance (%)")
ax2.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)

fig.suptitle("Revenue Drivers Identified by Gradient Boosting Models (Store #2)", fontsize=12, fontweight="bold", color="#1B365D")
plt.tight_layout()
plt.savefig("outputs/d2_feature_importance.png", dpi=180)
plt.close()

print("\nAll 4 D2 charts saved in outputs/:")
print("  1. outputs/d2_all_models_validation.png")
print("  2. outputs/d2_metrics_comparison.png")
print("  3. outputs/d2_best_model_42day_revenue.png")
print("  4. outputs/d2_feature_importance.png")
