"""
Statistical Analysis Project (2026)
Dataset: WHO Life Expectancy Data (Life_Expectancy_Data.csv)
Course: Statistical Analysis

This script performs:
1. Data Loading & Overview
2. One-Dimensional (1D) Descriptive Statistics & Exploratory Data Analysis (EDA)
3. One-Dimensional Graphical Analysis (Bar Chart, Pie Charts, Histograms, Boxplots)
4. Two-Dimensional (2D) Correlation & Simple Linear Regression Analysis
5. Bonus A: Sampling Distribution of the Sample Mean (Central Limit Theorem)
6. Bonus B: Population Parameter Estimation (95% Confidence Interval)
7. Bonus C: Hypothesis Testing (Independent t-test & Correlation Significance Test)
8. Bonus D: Simple Machine Learning Model (Multiple Linear Regression)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Make plots clean and readable
sns.set_theme(style="whitegrid")
os.makedirs("charts", exist_ok=True)


def describe_variable(series, name):
    """Calculate and print central tendency, spread, shape, and outlier stats."""
    mean_val = series.mean()
    median_val = series.median()
    mode_val = series.mode().iloc[0]
    min_val = series.min()
    max_val = series.max()
    range_val = max_val - min_val
    var_val = series.var(ddof=1)
    std_val = series.std(ddof=1)
    q1 = series.quantile(0.25)
    q2 = series.quantile(0.50)
    q3 = series.quantile(0.75)
    iqr_val = q3 - q1
    skew_val = series.skew()
    kurt_val = series.kurt()

    # Round the fences to avoid floating-point errors
    # (e.g. 48.500000000000014 instead of 48.5, which would wrongly flag 48.5)
    lower_bound = round(q1 - 1.5 * iqr_val, 6)
    upper_bound = round(q3 + 1.5 * iqr_val, 6)
    low_out = series[series < lower_bound]
    high_out = series[series > upper_bound]
    outliers = pd.concat([low_out, high_out])

    print(f"\n--- {name} ---")
    print(f"Count       : {len(series)}")
    print(f"Mean        : {mean_val:.4f}")
    print(f"Median (Q2) : {median_val:.4f}")
    print(f"Mode        : {mode_val:.4f}")
    print(f"Minimum     : {min_val:.4f}")
    print(f"Maximum     : {max_val:.4f}")
    print(f"Range       : {range_val:.4f}")
    print(f"Variance    : {var_val:.4f}")
    print(f"Std Dev     : {std_val:.4f}")
    print(f"Q1 (25%)    : {q1:.4f}")
    print(f"Q3 (75%)    : {q3:.4f}")
    print(f"IQR         : {iqr_val:.4f}")
    print(f"Skewness    : {skew_val:.4f}")
    print(f"Kurtosis    : {kurt_val:.4f}")
    print(f"IQR Bounds  : [{lower_bound:.4f}, {upper_bound:.4f}]")
    print(
        f"Outliers    : {len(outliers)} ({len(outliers) / len(series) * 100:.2f}%)"
        f" -> {len(low_out)} low, {len(high_out)} high"
    )
    return low_out, high_out


# ==============================================================================
# 1. DATA LOADING & OVERVIEW
# ==============================================================================
print("=" * 70)
print("1. DATA LOADING & OVERVIEW")
print("=" * 70)

df = pd.read_csv("Life_Expectancy_Data.csv")
# Remove extra spaces around some column names (e.g., 'Life expectancy ' -> 'Life expectancy')
df.columns = df.columns.str.strip()

# The original Kaggle file has 2,938 rows with missing values.
# Keep only complete rows (our cleaned file already has none, so nothing is lost).
rows_before = len(df)
df = df.dropna().reset_index(drop=True)
print(f"Rows before removing missing values: {rows_before}")

print(f"Rows (Observations) : {df.shape[0]}")
print(f"Columns (Variables) : {df.shape[1]}")
print(f"Missing Values      : {int(df.isna().sum().sum())}")
print(f"Duplicate Rows      : {int(df.duplicated().sum())}")
print(f"Unique Countries    : {df['Country'].nunique()}")
print(f"Year Range          : {df['Year'].min()} to {df['Year'].max()}")

# Categorical frequency: Status (Developed vs Developing)
status_counts = df["Status"].value_counts()
status_pct = df["Status"].value_counts(normalize=True) * 100
print("\nDevelopment Status Counts:")
for label in status_counts.index:
    print(f"  {label:12s}: {status_counts[label]} ({status_pct[label]:.2f}%)")

# Create a simple Life Expectancy Category column for Bar/Pie chart visualization
df["Life_Group"] = pd.cut(
    df["Life expectancy"],
    bins=[0, 60, 75, 100],
    labels=["Low (< 60 yrs)", "Medium (60 - 75 yrs)", "High (> 75 yrs)"],
)
life_group_counts = (
    df["Life_Group"]
    .value_counts()
    .reindex(["Low (< 60 yrs)", "Medium (60 - 75 yrs)", "High (> 75 yrs)"])
)
print("\nLife Expectancy Group Counts:")
for label in life_group_counts.index:
    pct = life_group_counts[label] / len(df) * 100
    print(f"  {label:22s}: {life_group_counts[label]} ({pct:.2f}%)")


# ==============================================================================
# 2. ONE-DIMENSIONAL (1D) DESCRIPTIVE STATISTICS
# ==============================================================================
print("\n" + "=" * 70)
print("2. ONE-DIMENSIONAL DESCRIPTIVE STATISTICS (EDA)")
print("=" * 70)

main_vars = [
    "Life expectancy",
    "Schooling",
    "Adult Mortality",
    "GDP",
    "Income composition of resources",
    "BMI",
]
outlier_info = {}
for col in main_vars:
    outlier_info[col] = describe_variable(df[col], col)

# Which development group do the Life expectancy outliers belong to?
le_low, le_high = outlier_info["Life expectancy"]
print("\nLife expectancy outliers by Status:")
print(df.loc[pd.concat([le_low, le_high]).index, "Status"].value_counts().to_string())

# Data quality check: values that are not realistic for the variable
print("\nData Quality Check (unrealistic values in the source data):")
print(f"  BMI < 15 (severely underweight)    : {(df['BMI'] < 15).sum()} rows")
print(f"  BMI > 40 (beyond severe obesity)    : {(df['BMI'] > 40).sum()} rows")
print(
    f"  Adult Mortality < 10 per 1,000      : {(df['Adult Mortality'] < 10).sum()} rows"
)
print(
    f"  Income composition = 0              : {(df['Income composition of resources'] == 0).sum()} rows"
)
print(f"  GDP < 50 USD per capita             : {(df['GDP'] < 50).sum()} rows")

print("\nLife Expectancy Summary by Development Status:")
status_summary = df.groupby("Status")["Life expectancy"].agg(
    ["count", "mean", "median", "std", "min", "max"]
)
print(status_summary.round(4))


# ==============================================================================
# 3. ONE-DIMENSIONAL GRAPHICAL ANALYSIS
# ==============================================================================
print("\n" + "=" * 70)
print("3. GENERATING 1D GRAPHS (BAR, PIE, HISTOGRAM, BOXPLOT)")
print("=" * 70)

# Chart 1: Bar Chart & Pie Charts
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Bar chart of Status
colors_status = ["#2E86AB", "#F18F01"]
bars = axes[0].bar(
    status_counts.index, status_counts.values, color=colors_status, edgecolor="black"
)
axes[0].set_title("Country Status (Bar Chart)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Development Status")
axes[0].set_ylabel("Number of Observations")
for bar in bars:
    h = bar.get_height()
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        h + 20,
        f"{int(h)}",
        ha="center",
        fontweight="bold",
    )

# Pie chart of Status
axes[1].pie(
    status_counts.values,
    labels=status_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=colors_status,
    explode=(0, 0.06),
)
axes[1].set_title(
    "Development Status Share (Pie Chart)", fontsize=12, fontweight="bold"
)

# Pie chart of Life Expectancy Groups
colors_life = ["#D9534F", "#F0AD4E", "#5CB85C"]
axes[2].pie(
    life_group_counts.values,
    labels=life_group_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=colors_life,
)
axes[2].set_title(
    "Life Expectancy Categories (Pie Chart)", fontsize=12, fontweight="bold"
)

plt.tight_layout()
plt.savefig("charts/01_status_bar_and_pie.png", dpi=300)
plt.close()

# Chart 2: Histograms with Mean & Median lines
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
hist_vars = ["Life expectancy", "Schooling", "Adult Mortality", "GDP"]
hist_colors = ["#2E86AB", "#4CAF50", "#E07A5F", "#8E44AD"]

for ax, col, color in zip(axes.flat, hist_vars, hist_colors):
    data_col = df[col]
    ax.hist(data_col, bins=25, color=color, alpha=0.75, edgecolor="black")
    mean_v = data_col.mean()
    med_v = data_col.median()
    ax.axvline(
        mean_v, color="red", linestyle="--", linewidth=2, label=f"Mean = {mean_v:.2f}"
    )
    ax.axvline(
        med_v, color="black", linestyle="-", linewidth=2, label=f"Median = {med_v:.2f}"
    )
    ax.set_title(f"Histogram of {col}", fontsize=12, fontweight="bold")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    ax.legend()

plt.tight_layout()
plt.savefig("charts/02_histograms.png", dpi=300)
plt.close()

# Chart 3: Boxplots (Spread & Outliers)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

sns.boxplot(y=df["Life expectancy"], ax=axes[0, 0], color="#2E86AB")
axes[0, 0].set_title(
    "Boxplot of Life Expectancy (All Data)", fontsize=12, fontweight="bold"
)

sns.boxplot(
    x="Status",
    y="Life expectancy",
    hue="Status",
    data=df,
    ax=axes[0, 1],
    palette={"Developing": "#2E86AB", "Developed": "#F18F01"},
    legend=False,
)
axes[0, 1].set_title(
    "Life Expectancy by Development Status", fontsize=12, fontweight="bold"
)

sns.boxplot(y=df["Schooling"], ax=axes[1, 0], color="#4CAF50")
axes[1, 0].set_title("Boxplot of Schooling (Years)", fontsize=12, fontweight="bold")

sns.boxplot(y=df["Adult Mortality"], ax=axes[1, 1], color="#E07A5F")
axes[1, 1].set_title("Boxplot of Adult Mortality", fontsize=12, fontweight="bold")

plt.tight_layout()
plt.savefig("charts/03_boxplots.png", dpi=300)
plt.close()
print("Saved 1D charts to charts/ folder.")


# ==============================================================================
# 4. TWO-DIMENSIONAL (2D) CORRELATION & SIMPLE LINEAR REGRESSION
# ==============================================================================
print("\n" + "=" * 70)
print("4. CORRELATION & SIMPLE LINEAR REGRESSION")
print("=" * 70)

corr_cols = [
    "Life expectancy",
    "Schooling",
    "Income composition of resources",
    "Adult Mortality",
    "GDP",
    "BMI",
    "Alcohol",
    "Total expenditure",
]
corr_matrix = df[corr_cols].corr(method="pearson")
print("\nPearson Correlation with Life expectancy:")
print(corr_matrix["Life expectancy"].sort_values(ascending=False).round(4))

# Chart 4: Correlation Heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5
)
plt.title(
    "Correlation Matrix of Key Numerical Variables", fontsize=13, fontweight="bold"
)
plt.tight_layout()
plt.savefig("charts/04_correlation_heatmap.png", dpi=300)
plt.close()

# Simple Linear Regression for 3 key predictors
reg_pairs = [
    ("Schooling", "Life expectancy"),
    ("Adult Mortality", "Life expectancy"),
    ("GDP", "Life expectancy"),
]

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, (x_col, y_col) in zip(axes, reg_pairs):
    x = df[x_col]
    y = df[y_col]
    res = stats.linregress(x, y)
    r2 = res.rvalue**2
    y_pred = res.intercept + res.slope * x
    rmse = np.sqrt(np.mean((y - y_pred) ** 2))

    print(f"\nSimple Linear Regression: {y_col} ~ {x_col}")
    print(f"  Equation  : y_hat = {res.intercept:.4f} + ({res.slope:.4f}) * {x_col}")
    print(f"  Pearson r : {res.rvalue:.4f}")
    print(f"  R-squared : {r2:.4f} ({r2 * 100:.2f}% of variance explained)")
    print(f"  RMSE      : {rmse:.4f}")
    print(f"  p-value   : {res.pvalue:.4e}")

    ax.scatter(x, y, alpha=0.35, s=18, color="#2E86AB", label="Data points")
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = res.intercept + res.slope * x_line
    ax.plot(x_line, y_line, color="red", linewidth=2.2, label=f"Fit (R^2 = {r2:.3f})")
    ax.set_title(
        f"{y_col} vs. {x_col}\nr = {res.rvalue:.3f}", fontsize=11, fontweight="bold"
    )
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.legend()

plt.tight_layout()
plt.savefig("charts/05_regression_plots.png", dpi=300)
plt.close()

# Check the GDP pattern: is the effect of GDP stronger for poorer countries?
gdp_median = df["GDP"].median()
print("\nGDP effect below vs. above the median GDP:")
for label, part in [
    ("GDP <= median", df[df["GDP"] <= gdp_median]),
    ("GDP >  median", df[df["GDP"] > gdp_median]),
]:
    res_part = stats.linregress(part["GDP"], part["Life expectancy"])
    print(
        f"  {label} (n={len(part)}): r = {res_part.rvalue:.4f}, "
        f"slope = {res_part.slope * 1000:.4f} years per extra 1,000 USD"
    )
res_log = stats.linregress(np.log10(df["GDP"]), df["Life expectancy"])
print(
    f"  Using log10(GDP) instead: r = {res_log.rvalue:.4f}, R-squared = {res_log.rvalue ** 2:.4f}, "
    f"slope = {res_log.slope:.4f} years per 10x GDP"
)

# Correlation between two predictors (important for the multiple regression)
print(
    f"\nCorrelation Schooling vs Income composition: "
    f"r = {corr_matrix.loc['Schooling', 'Income composition of resources']:.4f}"
)


# ==============================================================================
# 5. BONUS A: SAMPLING DISTRIBUTION (CENTRAL LIMIT THEOREM)
# ==============================================================================
print("\n" + "=" * 70)
print("5. BONUS A: SAMPLING DISTRIBUTION OF THE SAMPLE MEAN")
print("=" * 70)

population = df["Life expectancy"].values
pop_mean = np.mean(population)
pop_std = np.std(population, ddof=0)  # Population standard deviation

print(f"Population Size (N) : {len(population)}")
print(f"Population Mean (mu): {pop_mean:.4f}")
print(f"Population Std (sig): {pop_std:.4f}")

rng = np.random.default_rng(42)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, n in zip(axes, [30, 50]):
    num_samples = 1000
    sample_means = []
    for _ in range(num_samples):
        sample = rng.choice(population, size=n, replace=False)
        sample_means.append(np.mean(sample))
    sample_means = np.array(sample_means)

    theoretical_se = pop_std / np.sqrt(n)
    empirical_mean = np.mean(sample_means)
    empirical_se = np.std(sample_means, ddof=1)

    print(f"\nSample Size n = {n} ({num_samples} random samples):")
    print(
        f"  Theoretical Mean (mu_xbar) : {pop_mean:.4f} | Empirical Mean : {empirical_mean:.4f}"
    )
    print(
        f"  Theoretical SE (sig/sqrt(n)): {theoretical_se:.4f} | Empirical SE   : {empirical_se:.4f}"
    )

    ax.hist(
        sample_means,
        bins=25,
        density=True,
        color="#2E86AB",
        alpha=0.7,
        edgecolor="black",
        label="Sample Means",
    )
    x_grid = np.linspace(sample_means.min(), sample_means.max(), 200)
    normal_pdf = stats.norm.pdf(x_grid, loc=pop_mean, scale=theoretical_se)
    ax.plot(x_grid, normal_pdf, "r-", linewidth=2.2, label="Theoretical Normal Curve")
    ax.axvline(
        pop_mean,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label=f"mu = {pop_mean:.2f}",
    )
    ax.set_title(f"Sampling Distribution (n = {n})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Sample Mean of Life Expectancy")
    ax.set_ylabel("Density")
    ax.legend()

plt.tight_layout()
plt.savefig("charts/06_sampling_distribution.png", dpi=300)
plt.close()


# ==============================================================================
# 6. BONUS B: PARAMETER ESTIMATION (95% CONFIDENCE INTERVAL FROM SAMPLE)
# ==============================================================================
print("\n" + "=" * 70)
print("6. BONUS B: PARAMETER ESTIMATION (95% CONFIDENCE INTERVAL)")
print("=" * 70)

sample_50 = df["Life expectancy"].sample(n=50, random_state=42)
n_est = len(sample_50)
x_bar = sample_50.mean()
s_est = sample_50.std(ddof=1)
se_est = s_est / np.sqrt(n_est)
t_crit = stats.t.ppf(0.975, df=n_est - 1)
margin_error = t_crit * se_est
ci_lower = x_bar - margin_error
ci_upper = x_bar + margin_error

print(f"Random Sample Size (n) : {n_est}")
print(f"Sample Mean (x_bar)    : {x_bar:.4f}")
print(f"Sample Std Dev (s)     : {s_est:.4f}")
print(f"Standard Error (s/rn)  : {se_est:.4f}")
print(f"t-critical (df=49, 95%): {t_crit:.4f}")
print(f"Margin of Error        : {margin_error:.4f}")
print(f"95% CI for mu          : [{ci_lower:.4f}, {ci_upper:.4f}]")
print(
    f"True Population mu     : {pop_mean:.4f} (Inside CI? {ci_lower <= pop_mean <= ci_upper})"
)


# ==============================================================================
# 7. BONUS C: HYPOTHESIS TESTING
# ==============================================================================
print("\n" + "=" * 70)
print("7. BONUS C: HYPOTHESIS TESTING (alpha = 0.05)")
print("=" * 70)

# Test 1: Independent Two-Sample t-test (Developed vs Developing)
dev_group = df[df["Status"] == "Developed"]["Life expectancy"]
devg_group = df[df["Status"] == "Developing"]["Life expectancy"]

t_stat_group, p_val_group = stats.ttest_ind(dev_group, devg_group, equal_var=False)
print("\nTest 1: Welch Two-Sample t-test (Developed vs Developing)")
print(
    f"  Developed  (n={len(dev_group)}): Mean = {dev_group.mean():.4f}, Std = {dev_group.std(ddof=1):.4f}"
)
print(
    f"  Developing (n={len(devg_group)}): Mean = {devg_group.mean():.4f}, Std = {devg_group.std(ddof=1):.4f}"
)
print(f"  Mean Difference : {dev_group.mean() - devg_group.mean():.4f} years")
print(f"  t-statistic     : {t_stat_group:.4f}")
print(f"  p-value         : {p_val_group:.4e}")
print(
    "  Decision        : Reject H0 (Significant difference)"
    if p_val_group < 0.05
    else "  Decision: Fail to reject H0"
)

# Test 2: Correlation Significance Test (Schooling vs Life expectancy)
r_sch, p_sch = stats.pearsonr(df["Schooling"], df["Life expectancy"])
n_tot = len(df)
t_stat_corr = r_sch * np.sqrt((n_tot - 2) / (1 - r_sch**2))
print("\nTest 2: Pearson Correlation Significance Test (Schooling vs Life expectancy)")
print(f"  Sample size (n) : {n_tot}, df = {n_tot - 2}")
print(f"  Pearson r       : {r_sch:.4f}")
print(f"  t-statistic     : {t_stat_corr:.4f}")
print(f"  p-value         : {p_sch:.4e}")
print(
    "  Decision        : Reject H0 (Significant linear correlation)"
    if p_sch < 0.05
    else "  Decision: Fail to reject H0"
)

# Chart 7: Mean Life Expectancy Comparison with 95% CI bars & Sample CI
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

means = [dev_group.mean(), devg_group.mean()]
cis = [
    1.96 * dev_group.std(ddof=1) / np.sqrt(len(dev_group)),
    1.96 * devg_group.std(ddof=1) / np.sqrt(len(devg_group)),
]
axes[0].bar(
    ["Developed", "Developing"],
    means,
    yerr=cis,
    capsize=8,
    color=["#F18F01", "#2E86AB"],
    edgecolor="black",
)
axes[0].set_title(
    "Mean Life Expectancy by Status (with 95% CI)", fontsize=12, fontweight="bold"
)
axes[0].set_ylabel("Mean Life Expectancy (Years)")
axes[0].set_ylim(0, 90)
for idx, m in enumerate(means):
    axes[0].text(idx, m + 2.5, f"{m:.2f} yrs", ha="center", fontweight="bold")

# Visualize 95% CI from n=50 sample vs True Population Mean
axes[1].errorbar(
    x=[x_bar],
    y=[1],
    xerr=[margin_error],
    fmt="o",
    color="#2E86AB",
    ecolor="#2E86AB",
    elinewidth=3,
    capsize=10,
    markersize=9,
    label=f"Sample Mean = {x_bar:.2f} (95% CI)",
)
axes[1].axvline(
    pop_mean,
    color="red",
    linestyle="--",
    linewidth=2.2,
    label=f"True Population Mean = {pop_mean:.2f}",
)
axes[1].set_yticks([])
axes[1].set_xlim(62, 76)
axes[1].set_xlabel("Life Expectancy (Years)")
axes[1].set_title(
    "95% Confidence Interval (n = 50) vs Population Mean",
    fontsize=12,
    fontweight="bold",
)
axes[1].legend()

plt.tight_layout()
plt.savefig("charts/07_hypothesis_and_ci.png", dpi=300)
plt.close()


# ==============================================================================
# 8. BONUS D: SIMPLE MACHINE LEARNING MODEL (MULTIPLE LINEAR REGRESSION)
# ==============================================================================
print("\n" + "=" * 70)
print("8. BONUS D: SIMPLE ML MODEL (MULTIPLE LINEAR REGRESSION)")
print("=" * 70)

features = [
    "Schooling",
    "Adult Mortality",
    "Income composition of resources",
    "GDP",
    "BMI",
]
X = df[features]
y = df["Life expectancy"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print(f"Training Set Size : {len(X_train)} rows (80%)")
print(f"Testing Set Size  : {len(X_test)} rows (20%)")
print(f"Intercept         : {model.intercept_:.4f}")
print("Feature Coefficients:")
for feat, coef in zip(features, model.coef_):
    print(f"  {feat:32s}: {coef:.6f}")
print(f"Train R-squared   : {train_r2:.4f}")
print(f"Test R-squared    : {test_r2:.4f} ({test_r2 * 100:.2f}% variance explained)")
print(f"Test MAE          : {test_mae:.4f} years")
print(f"Test RMSE         : {test_rmse:.4f} years")

# Chart 8: Actual vs Predicted Life Expectancy
plt.figure(figsize=(7, 6))
plt.scatter(
    y_test,
    y_test_pred,
    alpha=0.6,
    color="#2E86AB",
    edgecolor="black",
    s=40,
    label="Test Predictions",
)
min_val = min(y_test.min(), y_test_pred.min())
max_val = max(y_test.max(), y_test_pred.max())
plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    "r--",
    linewidth=2,
    label="Ideal Prediction (y = x)",
)
plt.title(
    f"Multiple Linear Regression: Actual vs. Predicted\nTest R^2 = {test_r2:.3f}, RMSE = {test_rmse:.2f} yrs",
    fontsize=12,
    fontweight="bold",
)
plt.xlabel("Actual Life Expectancy (Years)")
plt.ylabel("Predicted Life Expectancy (Years)")
plt.legend()
plt.tight_layout()
plt.savefig("charts/08_ml_actual_vs_predicted.png", dpi=300)
plt.close()

print("\nAll analysis steps completed successfully!")
