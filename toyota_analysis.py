"""Toyota used cars | Exploratory analysis by Manojkumar Reddy Varimadugu."""
# %% Setup and data quality
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression

sns.set_theme(style="whitegrid", palette="colorblind")
source = Path("toyota.csv")
out = Path("outputs")
if not source.exists():
    raise FileNotFoundError("Put toyota.csv in the project folder and run from there.")
out.mkdir(exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(out / f"{name}.png", dpi=140)
    plt.show()
    plt.close()


df = pd.read_csv(source)
df.columns = df.columns.str.strip()
numeric = ["price", "mileage", "mpg", "tax", "engineSize"]
categories = ["model", "transmission", "fuelType"]
required = ["year"] + numeric + categories
missing = set(required) - set(df)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")
df = df[required].copy()
for col in categories:
    df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
for col in ["year"] + numeric:
    df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df.loc[df[col] < 0, col] = np.nan

print("Rows:", len(df), "Potential duplicates:", df.duplicated().sum())
print("Zero engine size:", df.engineSize.eq(0).sum(), "MPG above 150:", df.mpg.gt(150).sum())
df.loc[df.engineSize == 0, "engineSize"] = np.nan
print("Missing or invalid values:", df.isna().sum(), sep="\n")
if df.empty or df.year.isna().all() or df.price.isna().all():
    raise ValueError("The dataset needs valid years and prices.")

# %% 1. Descriptive statistics and distribution shapes
summary = df[numeric].agg(["count", "mean", "median", "var", "std", "skew", "kurt"]).T
print(summary.round(3))
summary.to_csv(out / "summary.csv")
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.flat, numeric):
    values = df[col].dropna()
    if values.empty:
        ax.axis("off")
        continue
    sns.histplot(values, bins=40, kde=values.nunique() > 1, ax=ax)
    ax.axvline(values.mean(), color="darkorange", label="Mean")
    ax.axvline(values.median(), color="black", linestyle="--", label="Median")
    ax.set_title(f"{col} | skew = {values.skew():.2f}")
    ax.legend()
axes.flat[-1].axis("off")
save("distributions")

# %% 2. Relationships between vehicle characteristics
print("Sample covariance", df[numeric].cov().round(2), sep="\n")
corr = df[["year"] + numeric].corr()
corr.to_csv(out / "correlations.csv")
plt.figure(figsize=(9, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("Pearson correlations | Toyota used cars")
save("correlations")

for x, y in [("mileage", "price"), ("engineSize", "mpg")]:
    pair = df[[x, y]].dropna()
    if len(pair) < 3 or pair.nunique().min() < 2:
        continue
    r, p = stats.pearsonr(pair[x], pair[y])
    print(f"{x} vs {y}: r = {r:.3f}, p = {p:.3g}, n = {len(pair)}")
    plt.figure(figsize=(9, 5))
    sns.scatterplot(data=df, x=x, y=y, hue="fuelType", alpha=0.55)
    plt.title(f"{x} vs {y} | Pearson r = {r:.2f}")
    save(f"{x}_{y}")
for fuel, group in df.groupby("fuelType"):
    valid = group[["engineSize", "mpg"]].dropna()
    if len(valid) >= 3 and valid.nunique().min() > 1:
        print(fuel, "engine size vs MPG:", round(valid.engineSize.corr(valid.mpg), 3))

# %% 3. Hybrid versus petrol prices
fuels = ["Petrol", "Hybrid"]
cars = df[df.fuelType.isin(fuels)].dropna(subset=["price"]).copy()
if cars.fuelType.nunique() == 2:
    prices = cars.groupby("fuelType").price
    print(prices.describe().round(2))
    petrol, hybrid = [prices.get_group(f) for f in fuels]
    print(f"Hybrid minus petrol median: GBP {hybrid.median() - petrol.median():,.2f}")
    if min(len(hybrid), len(petrol)) >= 2 and hybrid.var() + petrol.var() > 0:
        print("Welch test of mean prices:", stats.ttest_ind(hybrid, petrol, equal_var=False))
    yearly = cars.pivot_table(index="year", columns="fuelType", values="price", aggfunc="median")
    yearly = yearly.reindex(columns=fuels).dropna()
    yearly["difference"] = yearly.Hybrid - yearly.Petrol
    print(yearly)
    yearly.to_csv(out / "yearly_medians.csv")
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=cars, x="fuelType", y="price", order=fuels)
    plt.ylabel("Price (GBP)")
    plt.title("Price distribution by fuel type")
    save("fuel_prices")

    # Estimate an adjusted association, not a causal effect.
    controls = ["year", "engineSize", "mileage"]
    sample = cars.dropna(subset=controls)
    X = sample[controls].assign(is_hybrid=sample.fuelType.eq("Hybrid").astype(int))
    design = np.column_stack([np.ones(len(X)), X])
    if len(X) > design.shape[1] and np.linalg.matrix_rank(design) == design.shape[1]:
        model = LinearRegression().fit(X, sample.price)
        print("Coefficients (GBP per unit):", dict(zip(X.columns, model.coef_.round(2))))
    else:
        print("Insufficient independent observations for adjusted comparison.")
else:
    print("Both Petrol and Hybrid listings are required for a price comparison.")

# %% 4. Transformations and quantile bins for exploration
explore = df.copy()
skewed = [c for c in ["price", "mileage", "mpg", "tax"] if df[c].skew() > 0.75]
if skewed:
    fig, axes = plt.subplots(2, len(skewed), figsize=(5 * len(skewed), 7), squeeze=False)
    for i, col in enumerate(skewed):
        raw = df[col].dropna()
        logged = np.log1p(raw)
        explore[col + "_log1p"] = logged
        print(col, "skew (raw, log1p, sqrt):", np.round(
            [raw.skew(), logged.skew(), np.sqrt(raw).skew()], 3))
        for ax, values, title in [(axes[0, i], raw, col), (axes[1, i], logged, "log1p " + col)]:
            sns.histplot(values, bins=40, ax=ax)
            ax.set_xlabel(title)
    save("transforms")

for col, bins in [("mileage", 5), ("price", 4)]:
    if df[col].nunique() > 1:
        explore[col + "_bin"] = pd.qcut(df[col], bins, duplicates="drop")
explore["price_per_mile"] = df.price / df.mileage.replace(0, np.nan)
explore.to_csv(out / "exploration_only.csv", index=False)

# %% 5. Build a separate feature table without price-derived columns
features = df.drop(columns="price").copy()
reference_year = int(df.year.max())
features["car_age"] = reference_year - df.year
features["miles_per_year"] = df.mileage / features.car_age.clip(lower=1)
features["tax_per_litre"] = df.tax / df.engineSize
features["is_hybrid"] = df.fuelType.eq("Hybrid").astype("Int64")
features["is_automatic"] = df.transmission.eq("Automatic").astype("Int64")
print(features.iloc[:, -5:].assign(price=df.price).corr()["price"].drop("price").round(3))
encoded = pd.get_dummies(features, columns=categories, dummy_na=True, dtype=int)
encoded.to_csv(out / "features.csv", index=False)
print("Feature table:", encoded.shape, "Reference year:", reference_year)
