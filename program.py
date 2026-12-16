import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans

# K-NN 

df_2023 = pd.read_csv(
    "va_2023.csv")
df_2024 = pd.read_csv("va_2024.csv")
df_2025 = pd.read_csv("va_2025.csv")
df_2023.columns = df_2024.columns

df_2023['FIPS code'] = df_2023['FIPS code'].astype(str).str.zfill(5)
df_2024['FIPS code'] = df_2024["FIPS code"].astype(str).str.zfill(5)
df_2025["FIPS code"] = df_2025["FIPS code"].astype(str).str.zfill(5)

df_2023 = df_2023[df_2023["FIPS code"] != '00000'].copy()
df_2024 = df_2024[df_2024["FIPS code"] != "00000"].copy()
df_2025 = df_2025[df_2025["FIPS code"] != "00000"].copy()

numeric_columns = [
    "Total: Disability Compensation Recipients",
    "SCD rating: 0% to 20%",
    "SCD rating: 30% to 40%",
    "SCD rating: 50% to 60%",
    "SCD rating: 70% to 90%",
    "SCD rating: 100%",
    "Age: 17-44",
    "Age: 45-64",
    "Age: 65 or older",
    "Male",
    "Female"
]

for df in [df_2023, df_2024, df_2025]:
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

features = [
    "Total: Disability Compensation Recipients",
    "SCD rating: 0% to 20%",
    "SCD rating: 30% to 40%",
    "SCD rating: 50% to 60%",
    "SCD rating: 70% to 90%",
    "SCD rating: 100%",
    "Age: 17-44",
    "Age: 45-64",
    "Age: 65 or older",
    "Male",
    "Female"
]

features = [
    col for col in features
    if col in df_2023.columns and col in df_2024.columns
]

fips = "FIPS code"
total = "Total: Disability Compensation Recipients"

# 2023 inputs paired with actual 2024 totals
target_2024 = df_2024[[fips, total]].rename(
    columns={total: "next_year_total"}
)
train_data = df_2023[[fips] + features].merge(
    target_2024, on=fips, how="inner"
)

target_2025 = df_2025[[fips, "State", "County Name", total]].rename(
    columns={total: "next_year_total"}
)

# Match 2024 inputs to actual 2025 totals by county
test_data = df_2024[[fips] + features].merge(
    target_2025, on=fips, how="inner"
)

# Keep rows with a known answer in each table
train_data = train_data.dropna(subset=["next_year_total"])
test_data = test_data.dropna(subset=["next_year_total"])

X_train = train_data[features]           # 2023 inputs
y_train = train_data["next_year_total"]  # actual 2024 totals

X_test = test_data[features]             # 2024 inputs
y_test = test_data["next_year_total"]    # actual 2025 totals

model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=10
    )
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

import numpy as np
import matplotlib.pyplot as plt

actual = y_test.to_numpy()
upper = max(actual.max(), predictions.max())

plt.figure(figsize=(7, 7))
plt.scatter(actual, predictions, alpha=0.4, label="Counties")
plt.plot([0, upper], [0, upper], "k--", label="Perfect prediction")

# Fit a straight trend line through the plotted points
slope, intercept = np.polyfit(actual, predictions, 1)
x_line = np.array([actual.min(), actual.max()])
plt.plot(x_line, slope * x_line + intercept, color="deepink", label="Trend line")

plt.xlabel("Actual 2025 recipient count")
plt.ylabel("Predicted 2025 recipient count")
plt.title("Actual vs. predicted VA disability compensation recipients")
plt.legend()
plt.axis("equal")
plt.tight_layout()
plt.show()

high_cutoff = y_train.quantile(0.75)

results = test_data[[fips, "State", "County Name", "next_year_total"]].copy()
results["predicted_total"] = predictions
results["predicted_high"] = results["predicted_total"] >= high_cutoff
results["actually_high"] = results["next_year_total"] >= high_cutoff

print("High-count cutoff:", high_cutoff)
print(results.head())

mae = mean_absolute_error(y_test, predictions)
print("Average error in recipients:", mae)
# Include counties that were actually high, predicted high, or both
high_counties = results[
    results["actually_high"] | results["predicted_high"]
]

actual_25 = high_counties["next_year_total"].to_numpy()
predictions_25 = high_counties["predicted_total"].to_numpy()

lower = min(actual_25.min(), predictions_25.min())
upper = max(actual_25.max(), predictions_25.max())

plt.figure(figsize=(7, 7))
plt.scatter(actual_25, predictions_25, alpha=0.4, label="Counties")
plt.plot([lower, upper], [lower, upper], "k--", label="Perfect prediction")

slope, intercept = np.polyfit(actual_25, predictions_25, 1)
x_line = np.array([actual_25.min(), actual_25.max()])
plt.plot(x_line, slope * x_line + intercept, color="deeppink", label="Trend line")

plt.xlabel("Actual 2025 recipient count")
plt.ylabel("Predicted 2025 recipient count")
plt.title("Actual vs. predicted counts for high-recipient counties")
plt.legend()
plt.axis("equal")
plt.tight_layout()
plt.show()

# K- Means

df = pd.read_csv("va_2025.csv")

rating_columns = [
    "SCD rating: 0% to 20%",
    "SCD rating: 30% to 40%",
    "SCD rating: 50% to 60%",
    "SCD rating: 70% to 90%",
    "SCD rating: 100%"
]

total_column = "Total: Disability Compensation Recipients"
number_columns = rating_columns + [total_column]

for col in number_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

clean_df = df.dropna(subset=number_columns).copy()
clean_df = clean_df[clean_df[total_column] > 0].copy()

percentages_columns = []

for col in rating_columns:
    new_col = col + "_percent"
    clean_df[new_col] = (clean_df[col] / clean_df[total_column]) * 100
    percentages_columns.append(new_col)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clean_df["cluster"] = kmeans.fit_predict(clean_df[percentages_columns])

print("\nCounties per cluster")
print(clean_df["cluster"].value_counts().sort_index())

print("\nAverage rating percentages by cluster")
print(clean_df.groupby("cluster")[percentages_columns].mean().round(1))

# Keep the county ID and cluster from K-means
cluster_labels = clean_df[[fips, "cluster"]].copy()

# Make sure county IDs match, including leading zeros
cluster_labels[fips] = cluster_labels[fips].astype(str).str.zfill(5)
results[fips] = results[fips].astype(str).str.zfill(5)

# Put predictions and cluster labels side by side
comparison = results.merge(cluster_labels, on=fips, how="inner")

print(f"Matched {len(comparison)} of {len(results)} predicted counties")

# Compare predicted and actual high counts within each cluster
summary = comparison.groupby("cluster").agg(
    counties=(fips, "size"),
    predicted_high_pct=("predicted_high", "mean"),
    actually_high_pct=("actually_high", "mean")
)

pct_columns = ["predicted_high_pct", "actually_high_pct"]
summary[pct_columns] = (summary[pct_columns] * 100).round(1)

print(summary)

ax = summary[["predicted_high_pct", "actually_high_pct"]].plot(
    kind="bar",
    figsize=(8, 5),
    color=["steelblue", "deeppink"],
    rot=0
)

ax.set_xlabel("K-means cluster")
ax.set_ylabel("Counties meeting the top twenty-five percent cutoff")
ax.set_title("Predicted vs. actual high recipient counts by cluster")
ax.set_ylim(0, 100)
ax.legend(["Predicted high", "Actually high"])

plt.tight_layout()
plt.show()