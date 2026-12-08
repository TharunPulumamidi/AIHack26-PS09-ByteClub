from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error

data_folder = Path(__file__).resolve().parent / "data"

columns = ["engine_id", "cycle"]
columns += [f"setting_{i}" for i in range(1, 4)]
columns += [f"sensor_{i}" for i in range(1, 22)]

train = pd.read_csv(
    data_folder / "train_FD001.txt", sep=r"\s+", names=columns
)
test = pd.read_csv(
    data_folder / "test_FD001.txt", sep=r"\s+", names=columns
)
actual_rul = pd.read_csv(
    data_folder / "RUL_FD001.txt", sep=r"\s+", header=None
)[0].to_numpy()

# Calculate how many cycles each training engine had left at each row.
failure_cycle = train.groupby("engine_id")["cycle"].transform("max")
sensor_features = [f"sensor_{number}" for number in range(1, 22)]


def clean_sensor_readings(data):
    cleaned = data.sort_values(["engine_id", "cycle"]).copy()
    cleaned[sensor_features] = (
        cleaned.groupby("engine_id")[sensor_features]
        .transform(
            lambda readings: readings.rolling(window=5, min_periods=1)
            .median()
            .ffill()
        )
    )
    return cleaned


train = clean_sensor_readings(train)
test = clean_sensor_readings(test)
train["rul"] = failure_cycle - train["cycle"]

# Take the final available reading for each test engine, in engine ID order.
last_readings = (
    test.sort_values(["engine_id", "cycle"])
    .groupby("engine_id")
    .tail(1)
    .sort_values("engine_id")
)

features = [column for column in columns if column != "engine_id"]
model = HistGradientBoostingRegressor(random_state=42)
model.fit(train[features], train["rul"])
predicted_rul = model.predict(last_readings[features]).clip(min=0)

results = pd.DataFrame({
    "Engine": last_readings["engine_id"].to_numpy(),
    "Predicted cycles left": predicted_rul.round(1),
    "Actual cycles left": actual_rul,
})

print(results.head(10).to_string(index=False))
print(f"\nTest RMSE: {root_mean_squared_error(actual_rul, predicted_rul):.2f} cycles")
results.to_csv(data_folder.parent / "predictions.csv", index=False)
print("Saved predictions.csv")
replay = test[["engine_id", "cycle"]].copy()
replay["predicted_rul"] = model.predict(test[features]).clip(min=0)
replay.to_csv(data_folder.parent / "replay_predictions.csv", index=False)
print("Saved replay_predictions.csv")
# Baseline: assume every engine lasts as long as the typical training engine.
training_lifetimes = train.groupby("engine_id")["cycle"].max()
typical_lifetime = training_lifetimes.median()

baseline_rul = (typical_lifetime - last_readings["cycle"]).clip(lower=0)
baseline_rmse = root_mean_squared_error(actual_rul, baseline_rul)
model_rmse = root_mean_squared_error(actual_rul, predicted_rul)

print(f"Age-only baseline RMSE: {baseline_rmse:.2f} cycles")
print(f"Engine Pulse model RMSE: {model_rmse:.2f} cycles")
from math import expm1


def nasa_score(actual, predicted):
    total = 0.0
    for actual_cycles, predicted_cycles in zip(actual, predicted, strict=True):
        error = predicted_cycles - actual_cycles
        if error < 0:
            total += expm1(-error / 13)
        else:
            total += expm1(error / 10)
    return total


print(f"Age-only baseline NASA score: {nasa_score(actual_rul, baseline_rul):.2f}")
print(f"Engine Pulse NASA score: {nasa_score(actual_rul, predicted_rul):.2f}")
from sklearn.model_selection import train_test_split

# Hold out 20 complete engines for the warning simulation.
fit_ids, replay_ids = train_test_split(
    train["engine_id"].unique(), test_size=0.20, random_state=42
)
fit_data = train.loc[train["engine_id"].isin(fit_ids)]
warning_data = train.loc[train["engine_id"].isin(replay_ids)].copy()

warning_model = HistGradientBoostingRegressor(random_state=42)
warning_model.fit(fit_data[features], fit_data["rul"])
warning_data["predicted_rul"] = warning_model.predict(
    warning_data[features]
).clip(min=0)

# Use the dashboard's default threshold and require at least 5 cycles of notice.
alert_threshold = 20
minimum_notice = 5

alerts = warning_data.loc[
    (warning_data["predicted_rul"] <= alert_threshold)
    & (warning_data["rul"] > 0)
]
first_alerts = (
    alerts.sort_values(["engine_id", "cycle"])
    .drop_duplicates(subset="engine_id")
)

caught = int((first_alerts["rul"] >= minimum_notice).sum())
total = len(replay_ids)
premature = int((first_alerts["rul"] > alert_threshold).sum())

print(f"\nHeld-out engines in warning simulation: {total}")
print(f"Failures caught at least {minimum_notice} cycles early: "
      f"{caught}/{total} ({100 * caught / total:.1f}%)")
print(f"First alerts with more than {alert_threshold} actual cycles left: "
      f"{premature}/{total}")
from statistics import median
from time import perf_counter

# Use the last available reading from each test engine.
batch = last_readings[features]
batch_times_ms = []

for _ in range(10):
    start = perf_counter()
    model.predict(batch)
    batch_times_ms.append((perf_counter() - start) * 1000)

median_ms = median(batch_times_ms)
slowest_ms = max(batch_times_ms)

print(f"\nCPU inference batch size: {len(batch)} engines")
print(f"Median prediction time over 10 runs: {median_ms:.2f} ms")
print(f"Slowest prediction time over 10 runs: {slowest_ms:.2f} ms")
# Use one snapshot per held-out engine, about 75% through its history.
validation = warning_data.sort_values(["engine_id", "cycle"]).copy()
last_cycle = validation.groupby("engine_id")["cycle"].transform("max")
snapshots = (
    validation.loc[validation["cycle"] <= (0.75 * last_cycle)]
    .groupby("engine_id")
    .tail(1)
)

absolute_errors = (snapshots["predicted_rul"] - snapshots["rul"]).abs()
margin = float(absolute_errors.quantile(0.90))

results["Range low"] = (predicted_rul - margin).clip(min=0).round(1)
results["Range high"] = (predicted_rul + margin).round(1)
results.to_csv(data_folder.parent / "predictions.csv", index=False)

print(f"Saved predictions with estimated ranges. Margin: {margin:.1f} cycles")
import numpy as np

# Start with a fresh copy of the original test readings.
raw_test = pd.read_csv(
    data_folder / "test_FD001.txt", sep=r"\s+", names=columns
)
sensor_values = raw_test[sensor_features].to_numpy(dtype=float, copy=True)
rng = np.random.default_rng(42)

# Simulate missing values in about 10% of sensor readings.
missing = rng.random(sensor_values.shape) < 0.10
sensor_values[missing] = np.nan

# Add spikes to about 1% of the remaining sensor readings.
spikes = (rng.random(sensor_values.shape) < 0.01) & ~missing
sensor_scale = train[sensor_features].std().to_numpy()
sensor_values += spikes * (5 * sensor_scale)

raw_test[sensor_features] = sensor_values
stress_test = clean_sensor_readings(raw_test)
stress_last_readings = (
    stress_test.groupby("engine_id").tail(1).sort_values("engine_id")
)
stress_predictions = model.predict(stress_last_readings[features]).clip(min=0)
stress_rmse = root_mean_squared_error(actual_rul, stress_predictions)

print(f"\nClean test RMSE: {model_rmse:.2f} cycles")
print(f"Missing and noisy test RMSE: {stress_rmse:.2f} cycles")
print(f"RMSE change: {stress_rmse - model_rmse:+.2f} cycles")
docs_folder = data_folder.parent / "docs"
docs_folder.mkdir(exist_ok=True)

report = f"""# Engine Pulse — PS-09 Test Report

Team ByteClub · NASA C-MAPSS FD001

## Official FD001 test results

One prediction per test engine, at its final recorded cycle.
Lower is better for both metrics.

| Metric | Age-only baseline | Engine Pulse |
|---|---:|---:|
| RMSE (cycles) | {baseline_rmse:.2f} | {model_rmse:.2f} |
| NASA score | {nasa_score(actual_rul, baseline_rul):.2f} | {nasa_score(actual_rul, predicted_rul):.2f} |

## Early-warning simulation

A separate model was evaluated on {total} complete engine histories held
out from training for this simulation. The alert threshold was
{alert_threshold} predicted cycles remaining.

- Failures flagged at least {minimum_notice} cycles early: {caught}/{total}
  ({100 * caught / total:.1f}%)
- First alerts with more than {alert_threshold} actual cycles left:
  {premature}/{total}. These are also included in the early-alert count.

## CPU prediction time

- Batch size: {len(batch)} engines
- Median over 10 runs: {median_ms:.2f} ms
- Slowest run: {slowest_ms:.2f} ms
- Timing measures prediction after input preparation.

## Simulated sensor stress test

About 10% of sensor values were removed, with spikes added to about
1% of the remaining readings.

- Clean test RMSE: {model_rmse:.2f} cycles
- Missing and noisy test RMSE: {stress_rmse:.2f} cycles
- RMSE change: {stress_rmse - model_rmse:+.2f} cycles
"""

report_path = docs_folder / "TEST_REPORT.md"
report_path.write_text(report, encoding="utf-8")
print("Saved docs/TEST_REPORT.md")