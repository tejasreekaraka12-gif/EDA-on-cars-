# =============================================================================
# Exploratory Data Analysis on a Cars Dataset
# Student: Aasritha | Dataset: CarDekho Used Car Dataset (Manish Kumar, Kaggle)
# Dataset file expected in the same folder: cardekho_dataset.csv
# =============================================================================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
os.makedirs("charts", exist_ok=True)  # charts are saved here for the PDF report


# =============================================================================
# 1. LOAD AND INSPECT THE DATA
# =============================================================================
df = pd.read_csv("cardekho_dataset.csv")

print("Shape:", df.shape)
print("\nColumns:", list(df.columns))
print("\nSample rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)

# Separate numerical and categorical variables
numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = df.select_dtypes(exclude="number").columns.tolist()
print("\nNumerical columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

rows_before, cols_before = df.shape  # recorded for the before/after comparison


# =============================================================================
# 2. DATA QUALITY CHECKS AND CLEANING
# =============================================================================
# 2.1 Missing values and duplicates
print("\nMissing values per column:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())

# 2.2 'Unnamed: 0' is only an old row index, not a car attribute -> drop it
df = df.drop(columns=["Unnamed: 0"])

# 2.3 Inconsistent labels: strip spaces and check the unique values
for col in ["car_name", "brand", "model", "seller_type", "fuel_type", "transmission_type"]:
    df[col] = df[col].str.strip()
for col in ["seller_type", "fuel_type", "transmission_type"]:
    print(f"\n{col} categories:\n", df[col].value_counts())

# 2.4 Data type corrections: low-cardinality text columns become 'category'
for col in ["brand", "seller_type", "fuel_type", "transmission_type"]:
    df[col] = df[col].astype("category")

# 2.5 Invalid values: a car cannot have 0 seats
invalid_seats = (df["seats"] == 0).sum()
df = df[df["seats"] > 0]
print(f"\nRemoved {invalid_seats} rows with 0 seats (invalid).")

# 2.6 Outliers: check with the IQR rule before deciding anything
def iqr_outliers(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((series < low) | (series > high)).sum()), low, high

print("\nIQR outlier check:")
for col in ["km_driven", "selling_price", "engine", "max_power", "mileage"]:
    n, low, high = iqr_outliers(df[col])
    print(f"  {col}: {n} outliers outside [{low:.0f}, {high:.0f}]")

# Decision: luxury cars (Ferrari, Rolls-Royce etc.) are REAL expensive cars, so
# high prices are kept. They are handled by using a log scale in the charts.
# Decision: km_driven above 1,000,000 km is physically unrealistic for these
# cars and is treated as a data-entry error, so those rows are removed.
extreme_km = (df["km_driven"] > 1_000_000).sum()
df = df[df["km_driven"] <= 1_000_000]
print(f"Removed {extreme_km} rows with km_driven > 1,000,000 (likely entry errors).")

# 2.7 Helper columns for easier reading and plotting
df["price_lakh"] = df["selling_price"] / 100000          # price in lakh rupees
df["log_price"] = np.log10(df["selling_price"])          # reduces right skew

# 2.8 Before / after summary
rows_after, cols_after = df.shape
print("\n--- Dataset size before vs after cleaning ---")
print(f"Before: {rows_before} rows x {cols_before} columns")
print(f"After : {rows_after} rows x {cols_after} columns")
print(f"Rows removed: {rows_before - rows_after}")


# =============================================================================
# 3. DESCRIPTIVE STATISTICS
# =============================================================================
num_summary_cols = ["vehicle_age", "km_driven", "mileage", "engine",
                    "max_power", "seats", "selling_price"]
print("\nNumerical summary:\n", df[num_summary_cols].describe().round(2))
print("\nSkewness of price:", round(df["selling_price"].skew(), 2))
print("Mean price:", round(df["selling_price"].mean()),
      "| Median price:", round(df["selling_price"].median()))

print("\nCategorical summary:")
for col in ["brand", "seller_type", "fuel_type", "transmission_type"]:
    print(f"\n{col}: {df[col].nunique()} unique values, most common = {df[col].mode()[0]}")
    print(df[col].value_counts(normalize=True).head(5).mul(100).round(1).astype(str) + " %")


# =============================================================================
# 4. VISUAL EDA (9 charts, 5 chart types)
# =============================================================================
# ---- Univariate analysis ----------------------------------------------------
# Chart 1: bar chart - top 10 brands by number of listings
plt.figure(figsize=(9, 5))
top_brands = df["brand"].value_counts().head(10)
sns.barplot(x=top_brands.values, y=top_brands.index, color="steelblue")
plt.title("Chart 1: Top 10 Brands by Number of Listings")
plt.xlabel("Number of cars")
plt.ylabel("Brand")
plt.tight_layout()
plt.savefig("charts/chart1_top_brands.png", dpi=150)
plt.show()

# Chart 2: bar (count) plot - fuel type
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="fuel_type", order=df["fuel_type"].value_counts().index,
              color="darkorange")
plt.title("Chart 2: Number of Cars by Fuel Type")
plt.xlabel("Fuel type")
plt.ylabel("Number of cars")
plt.tight_layout()
plt.savefig("charts/chart2_fuel_type.png", dpi=150)
plt.show()

# Chart 3: histogram - price distribution (raw vs log)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(df["price_lakh"], bins=50, ax=axes[0], color="teal")
axes[0].set_title("Selling Price (Rs lakh)")
axes[0].set_xlabel("Price (lakh rupees)")
axes[0].set_ylabel("Number of cars")
sns.histplot(df["log_price"], bins=50, ax=axes[1], color="teal")
axes[1].set_title("Selling Price (log10 of Rs)")
axes[1].set_xlabel("log10(price in rupees)")
axes[1].set_ylabel("Number of cars")
fig.suptitle("Chart 3: Distribution of Selling Price")
plt.tight_layout()
plt.savefig("charts/chart3_price_distribution.png", dpi=150)
plt.show()

# ---- Bivariate analysis -----------------------------------------------------
# Chart 4: box plot - price by transmission type
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="transmission_type", y="selling_price", palette="Set2",
            hue="transmission_type", legend=False)
plt.yscale("log")
plt.title("Chart 4: Selling Price by Transmission Type (log scale)")
plt.xlabel("Transmission type")
plt.ylabel("Selling price (Rs, log scale)")
plt.tight_layout()
plt.savefig("charts/chart4_price_by_transmission.png", dpi=150)
plt.show()

# Chart 5: scatter plot - vehicle age vs price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df.sample(4000, random_state=42), x="vehicle_age",
                y="selling_price", alpha=0.35)
plt.yscale("log")
plt.title("Chart 5: Vehicle Age vs Selling Price (sample of 4,000 cars)")
plt.xlabel("Vehicle age (years)")
plt.ylabel("Selling price (Rs, log scale)")
plt.tight_layout()
plt.savefig("charts/chart5_age_vs_price.png", dpi=150)
plt.show()

# Chart 6: scatter plot - km driven vs price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df.sample(4000, random_state=42), x="km_driven",
                y="selling_price", alpha=0.35, color="crimson")
plt.yscale("log")
plt.title("Chart 6: Kilometres Driven vs Selling Price (sample of 4,000 cars)")
plt.xlabel("Kilometres driven")
plt.ylabel("Selling price (Rs, log scale)")
plt.tight_layout()
plt.savefig("charts/chart6_km_vs_price.png", dpi=150)
plt.show()

# Chart 7: bar plot - average price of top 10 brands (brands with >= 100 cars)
brand_stats = df.groupby("brand", observed=True)["price_lakh"].agg(["mean", "count"])
brand_stats = brand_stats[brand_stats["count"] >= 100].sort_values("mean", ascending=False)
plt.figure(figsize=(9, 5))
sns.barplot(x=brand_stats["mean"].head(10).values, y=brand_stats.head(10).index,
            color="purple")
plt.title("Chart 7: Top 10 Brands by Average Selling Price (brands with 100+ cars)")
plt.xlabel("Average price (lakh rupees)")
plt.ylabel("Brand")
plt.tight_layout()
plt.savefig("charts/chart7_avg_price_by_brand.png", dpi=150)
plt.show()

# Chart 8: box plot - price by fuel type
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="fuel_type", y="selling_price", hue="fuel_type",
            palette="Set3", legend=False)
plt.yscale("log")
plt.title("Chart 8: Selling Price by Fuel Type (log scale)")
plt.xlabel("Fuel type")
plt.ylabel("Selling price (Rs, log scale)")
plt.tight_layout()
plt.savefig("charts/chart8_price_by_fuel.png", dpi=150)
plt.show()

# ---- Multivariate analysis --------------------------------------------------
# Chart 9: heatmap - correlation between numerical features
corr_cols = ["vehicle_age", "km_driven", "mileage", "engine", "max_power",
             "seats", "selling_price"]
corr = df[corr_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Chart 9: Correlation Heatmap of Numerical Features")
plt.tight_layout()
plt.savefig("charts/chart9_correlation_heatmap.png", dpi=150)
plt.show()


# =============================================================================
# 5. KEY FINDINGS (all numbers calculated from the data)
# =============================================================================
print("\n================ KEY FINDINGS ================")

# Finding 1: most common brands and fuel types
top3 = df["brand"].value_counts(normalize=True).head(3).mul(100).round(1)
print("\n1. Top 3 brands share of listings (%):\n", top3)
fuel_share = df["fuel_type"].value_counts(normalize=True).mul(100).round(1)
print("   Fuel type share (%):\n", fuel_share)

# Finding 2: price distribution is right-skewed
print(f"\n2. Mean price Rs {df['selling_price'].mean():,.0f} vs median "
      f"Rs {df['selling_price'].median():,.0f}; skewness = "
      f"{df['selling_price'].skew():.2f}")

# Finding 3: automatic vs manual
trans_price = df.groupby("transmission_type", observed=True)["selling_price"].median()
print("\n3. Median price by transmission:\n", trans_price)

# Finding 4: age and km vs price
print(f"\n4. Correlation vehicle_age vs price : {corr.loc['vehicle_age', 'selling_price']:.2f}")
print(f"   Correlation km_driven vs price   : {corr.loc['km_driven', 'selling_price']:.2f}")

# Finding 5: strongest correlate of price
price_corr = corr["selling_price"].drop("selling_price").sort_values(key=abs, ascending=False)
print("\n5. Features ranked by correlation with price:\n", price_corr.round(2))

# Finding 6: brand price differences
print("\n6. Highest average price brands (100+ cars):\n",
      brand_stats["mean"].head(3).round(2))
print("   Lowest average price brands (100+ cars):\n",
      brand_stats["mean"].tail(3).round(2))

# Finding 7: fuel type price differences
print("\n7. Median price by fuel type:\n",
      df.groupby("fuel_type", observed=True)["selling_price"].median())

print("\nLimitations: no location/condition/accident data; only 4 Electric and "
      "44 LPG cars; data is a snapshot, so no price-over-time analysis.")
