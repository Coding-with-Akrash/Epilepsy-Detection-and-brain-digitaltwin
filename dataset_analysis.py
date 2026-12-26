import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings("ignore")

# Output directory for graphs
output_dir = "dataset_graphs"
os.makedirs(output_dir, exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/BEED_Data.csv")

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nColumns: {list(df.columns)}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")
print(f"\nTarget class distribution:\n{df['y'].value_counts().sort_index()}")

# Statistics
print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)
print(df.describe())

# Save summary to text file
with open(os.path.join(output_dir, "dataset_summary.txt"), "w") as f:
    f.write("DATASET OVERVIEW\n" + "=" * 60 + "\n")
    f.write(f"Shape: {df.shape}\n\n")
    f.write(f"Columns: {list(df.columns)}\n\n")
    f.write(f"Data types:\n{df.dtypes}\n\n")
    f.write(f"Missing values:\n{df.isnull().sum()}\n\n")
    f.write(f"Duplicate rows: {df.duplicated().sum()}\n\n")
    f.write(f"Target class distribution:\n{df['y'].value_counts().sort_index()}\n\n")
    f.write("DESCRIPTIVE STATISTICS\n" + "=" * 60 + "\n")
    f.write(df.describe().to_string())

plt.style.use("seaborn-v0_8")

# Set color palette
palette = sns.color_palette("tab10")

# ============================================================
# 1. CLASS DISTRIBUTION BAR CHART
# ============================================================
plt.figure(figsize=(8, 6))
class_counts = df["y"].value_counts().sort_index()
colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))
bars = plt.bar(class_counts.index, class_counts.values, color=colors, edgecolor="black", linewidth=1.2)
plt.title("Patient Class Distribution", fontsize=16, fontweight="bold", pad=15)
plt.xlabel("Class Label (y)", fontsize=12)
plt.ylabel("Number of Patients", fontsize=12)
plt.xticks(class_counts.index)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2.0, height + max(class_counts.values) * 0.02,
             f"{int(height)}", ha="center", va="bottom", fontweight="bold", fontsize=11)
plt.grid(axis="y", alpha=0.3, linestyle="--")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_class_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 2. CLASS DISTRIBUTION PIE CHART
# ============================================================
plt.figure(figsize=(8, 8))
colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))
wedges, texts, autotexts = plt.pie(class_counts.values, labels=[f"Class {i}" for i in class_counts.index],
                                    autopct="%1.1f%%", startangle=90, colors=colors,
                                    wedgeprops={"edgecolor": "white", "linewidth": 2})
for autotext in autotexts:
    autotext.set_fontsize(11)
    autotext.set_fontweight("bold")
    autotext.set_color("white")
plt.title("Patient Class Distribution (Pie)", fontsize=16, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "02_class_distribution_pie.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 3. FEATURE DISTRIBUTION HISTOGRAMS (all 16 features)
# ============================================================
feature_cols = [f"X{i}" for i in range(1, 17)]
n_features = len(feature_cols)
n_cols = 4
n_rows = int(np.ceil(n_features / n_cols))

fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
axes = axes.flatten()

for i, col in enumerate(feature_cols):
    axes[i].hist(df[col], bins=30, color=palette[i % len(palette)], edgecolor="black", alpha=0.7)
    axes[i].set_title(f"{col} Distribution", fontweight="bold", fontsize=12)
    axes[i].set_xlabel(col, fontsize=10)
    axes[i].set_ylabel("Frequency", fontsize=10)
    axes[i].grid(axis="y", alpha=0.3, linestyle="--")
    axes[i].axvline(df[col].mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean: {df[col].mean():.1f}")
    axes[i].axvline(df[col].median(), color="green", linestyle="--", linewidth=1.5, label=f"Median: {df[col].median():.1f}")
    axes[i].legend(fontsize=8, loc="upper right")

# Hide unused subplots
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Feature Distributions (All 16 Features)", fontsize=18, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(os.path.join(output_dir, "03_feature_distributions.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 4. CORRELATION HEATMAP
# ============================================================
plt.figure(figsize=(14, 12))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=False, cmap="RdBu_r", center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
            fmt=".2f")
plt.title("Feature Correlation Matrix", fontsize=18, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "04_correlation_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 5. CORRELATION WITH TARGET
# ============================================================
plt.figure(figsize=(10, 8))
target_corr = df.corr()["y"].drop("y").sort_values(ascending=True)
colors_bar = ["#d73027" if v < 0 else "#1a9850" for v in target_corr.values]
bars = plt.barh(target_corr.index, target_corr.values, color=colors_bar, edgecolor="black", linewidth=1)
plt.title("Feature Correlation with Target (y)", fontsize=16, fontweight="bold", pad=15)
plt.xlabel("Correlation Coefficient", fontsize=12)
plt.ylabel("Features", fontsize=12)
plt.grid(axis="x", alpha=0.3, linestyle="--")
for bar in bars:
    width = bar.get_width()
    plt.text(width + (0.01 if width >= 0 else -0.01), bar.get_y() + bar.get_height() / 2.0,
             f"{width:.2f}", va="center", ha="left" if width >= 0 else "right",
             fontweight="bold", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "05_target_correlation.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 6. BOX PLOTS BY CLASS FOR ALL FEATURES
# ============================================================
fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
axes = axes.flatten()

for i, col in enumerate(feature_cols):
    sns.boxplot(x="y", y=col, data=df, ax=axes[i], palette="Set3")
    axes[i].set_title(f"{col} by Class", fontweight="bold", fontsize=12)
    axes[i].set_xlabel("Class (y)", fontsize=10)
    axes[i].set_ylabel(col, fontsize=10)
    axes[i].grid(axis="y", alpha=0.3, linestyle="--")

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Feature Box Plots by Patient Class", fontsize=18, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(os.path.join(output_dir, "06_boxplots_by_class.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 7. VIOLIN PLOTS BY CLASS (top 8 features by correlation)
# ============================================================
top_features = target_corr.abs().sort_values(ascending=False).head(8).index.tolist()
n_top = len(top_features)
n_cols_v = 4
n_rows_v = int(np.ceil(n_top / n_cols_v))

fig, axes = plt.subplots(n_rows_v, n_cols_v, figsize=(20, 5 * n_rows_v))
axes = axes.flatten()

for i, col in enumerate(top_features):
    sns.violinplot(x="y", y=col, data=df, ax=axes[i], palette="Set2", cut=0)
    axes[i].set_title(f"{col} by Class", fontweight="bold", fontsize=12)
    axes[i].set_xlabel("Class (y)", fontsize=10)
    axes[i].set_ylabel(col, fontsize=10)
    axes[i].grid(axis="y", alpha=0.3, linestyle="--")

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Top 8 Features - Violin Plots by Class", fontsize=18, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(os.path.join(output_dir, "07_violin_top_features.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 8. TIME-SERIES PLOTS (sample patients per class)
# ============================================================
n_samples_per_class = 3
fig, axes = plt.subplots(n_samples_per_class, 4, figsize=(20, 10))
axes = axes.flatten()

sample_idx = 0
for cls in sorted(df["y"].unique()):
    class_rows = df[df["y"] == cls]
    samples = class_rows.sample(n=min(n_samples_per_class, len(class_rows)), random_state=42)
    for _, row in samples.iterrows():
        if sample_idx >= len(axes):
            break
        feature_values = [row[col] for col in feature_cols]
        ax = axes[sample_idx]
        ax.plot(range(1, 17), feature_values, marker="o", linewidth=2, markersize=4,
                color=palette[cls % len(palette)], label=f"Class {cls}")
        ax.set_title(f"Class {cls} - Sample {list(class_rows.index).index(row.name) + 1}", fontweight="bold", fontsize=11)
        ax.set_xlabel("Feature", fontsize=9)
        ax.set_ylabel("Value", fontsize=9)
        ax.set_xticks(range(1, 17))
        ax.set_xticklabels([f"X{i}" for i in range(1, 17)], rotation=45, fontsize=8)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=9)
        sample_idx += 1

# Hide unused subplots
for j in range(sample_idx, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Time-Series Feature Traces - Sample Patients by Class", fontsize=18, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(os.path.join(output_dir, "08_patient_timeseries.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 9. CLASS-BASED TIME SERIES AVERAGE
# ============================================================
plt.figure(figsize=(14, 8))
for cls in sorted(df["y"].unique()):
    class_rows = df[df["y"] == cls]
    mean_values = [class_rows[col].mean() for col in feature_cols]
    plt.plot(range(1, 17), mean_values, marker="o", linewidth=3, markersize=6,
             label=f"Class {cls} (n={len(class_rows)})",
             color=palette[cls % len(palette)])
plt.title("Average Feature Profile by Patient Class", fontsize=16, fontweight="bold", pad=15)
plt.xlabel("Feature", fontsize=12)
plt.ylabel("Mean Value", fontsize=12)
plt.xticks(range(1, 17), [f"X{i}" for i in range(1, 17)], rotation=45)
plt.grid(alpha=0.3, linestyle="--")
plt.legend(loc="best", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "09_average_profile_by_class.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 10. PAIRPLOT (sample for performance)
# ============================================================
sample_df = df.sample(n=min(500, len(df)), random_state=42)
pair_features = top_features[:4] + ["y"]
sns.pairplot(sample_df[pair_features], hue="y", palette="Set2", diag_kind="kde",
             plot_kws={"alpha": 0.6, "s": 20, "edgecolor": "black", "linewidth": 0.5})
plt.suptitle("Pairwise Feature Relationships (Sample)", fontsize=18, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "10_pairplot_sample.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 11. MISSING VALUES HEATMAP
# ============================================================
plt.figure(figsize=(12, 6))
missing = df.isnull()
if missing.sum().sum() > 0:
    sns.heatmap(missing, cbar=False, cmap="viridis", yticklabels=False)
    plt.title("Missing Values Heatmap", fontsize=16, fontweight="bold", pad=15)
else:
    plt.text(0.5, 0.5, "No Missing Values", ha="center", va="center", fontsize=20, fontweight="bold")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.axis("off")
    plt.title("Missing Values Heatmap", fontsize=16, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "11_missing_values.png"), dpi=150, bbox_inches="tight")
plt.close()

# ============================================================
# 12. OUTLIER DETECTION (IQR method) per feature
# ============================================================
outlier_counts = {}
for col in feature_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_counts[col] = outliers

plt.figure(figsize=(12, 6))
outlier_series = pd.Series(outlier_counts).sort_values(ascending=False)
colors_out = ["#d73027" if v > 0 else "#1a9850" for v in outlier_series.values]
bars = plt.bar(outlier_series.index, outlier_series.values, color=colors_out, edgecolor="black", linewidth=1)
plt.title("Outlier Count per Feature (IQR Method)", fontsize=16, fontweight="bold", pad=15)
plt.xlabel("Feature", fontsize=12)
plt.ylabel("Number of Outliers", fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3, linestyle="--")
for bar in bars:
    height = bar.get_height()
    if height > 0:
        plt.text(bar.get_x() + bar.get_width() / 2.0, height + max(outlier_series.values) * 0.02,
                 f"{int(height)}", ha="center", va="bottom", fontweight="bold", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "12_outlier_counts.png"), dpi=150, bbox_inches="tight")
plt.close()

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
print(f"All graphs saved to: {output_dir}/")
print(f"Summary saved to: {output_dir}/dataset_summary.txt")
print("\nGenerated files:")
for f in sorted(os.listdir(output_dir)):
    print(f"  - {f}")
