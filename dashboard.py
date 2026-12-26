import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import os
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Patient Dataset Analysis",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_style("whitegrid")

# ---------- Load data ----------
@st.cache_data
def load_data():
    return pd.read_csv("dataset/BEED_Data.csv")

df = load_data()
feature_cols = [f"X{i}" for i in range(1, 17)]
target_col = "y"

# ---------- Sidebar ----------
st.sidebar.title("🏥 Dataset Analysis")
st.sidebar.markdown("---")

st.sidebar.subheader("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Dataset Overview", "Class Distribution", "Feature Distributions",
     "Correlation Analysis", "Box & Violin Plots", "Patient Time-Series",
     "Outlier Detection", "Patient Explorer"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
selected_class = st.sidebar.multiselect(
    "Filter by Class (y)",
    options=sorted(df[target_col].unique()),
    default=sorted(df[target_col].unique()),
)

filtered_df = df[df[target_col].isin(selected_class)] if selected_class else df

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset Stats**")
st.sidebar.markdown(f"Total rows: {len(df):,}")
st.sidebar.markdown(f"Features: {len(feature_cols)}")
st.sidebar.markdown(f"Classes: {sorted(df[target_col].unique())}")
st.sidebar.markdown(f"Missing values: {df.isnull().sum().sum()}")
st.sidebar.markdown(f"Duplicates: {df.duplicated().sum()}")

# ---------- Helper: save fig to bytes ----------
def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf

# ---------- Page: Dataset Overview ----------
if page == "Dataset Overview":
    st.title("📊 Dataset Overview")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Patients", f"{len(df):,}")
    with col2:
        st.metric("Features", len(feature_cols))
    with col3:
        st.metric("Target Classes", df[target_col].nunique())
    with col4:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("---")

    st.subheader("📋 Data Preview")
    st.dataframe(df.head(20), use_container_width=True, height=350)

    st.subheader("📈 Descriptive Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("📊 Data Types")
    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Non-Null Count": df.notnull().sum(),
        "Null Count": df.isnull().sum(),
    })
    st.dataframe(dtype_df, use_container_width=True)

    st.subheader("⚖️ Class Distribution Summary")
    class_counts = df[target_col].value_counts().sort_index()
    class_df = pd.DataFrame({
        "Class": class_counts.index,
        "Count": class_counts.values,
        "Percentage": (class_counts.values / len(df) * 100).round(2),
    })
    st.dataframe(class_df, use_container_width=True, hide_index=True)

# ---------- Page: Class Distribution ----------
elif page == "Class Distribution":
    st.title("⚖️ Patient Class Distribution")
    st.markdown("---")

    class_counts = filtered_df[target_col].value_counts().sort_index()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Bar Chart")
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))
        bars = ax.bar(class_counts.index.astype(str), class_counts.values,
                      color=colors, edgecolor="black", linewidth=1.2)
        ax.set_title("Patient Class Distribution", fontsize=16, fontweight="bold", pad=15)
        ax.set_xlabel("Class Label (y)", fontsize=12)
        ax.set_ylabel("Number of Patients", fontsize=12)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, height + max(class_counts.values) * 0.02,
                    f"{int(height)}", ha="center", va="bottom", fontweight="bold")
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.subheader("Pie Chart")
        fig, ax = plt.subplots(figsize=(8, 8))
        colors = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))
        wedges, texts, autotexts = ax.pie(
            class_counts.values,
            labels=[f"Class {i}" for i in class_counts.index],
            autopct="%1.1f%%", startangle=90, colors=colors,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
        )
        for autotext in autotexts:
            autotext.set_fontsize(11)
            autotext.set_fontweight("bold")
            autotext.set_color("white")
        ax.set_title("Patient Class Distribution (Pie)", fontsize=16, fontweight="bold", pad=15)
        st.pyplot(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Class Count Table")
    class_df = pd.DataFrame({
        "Class": class_counts.index,
        "Count": class_counts.values,
        "Percentage": (class_counts.values / len(filtered_df) * 100).round(2),
    })
    st.dataframe(class_df, use_container_width=True, hide_index=True)

# ---------- Page: Feature Distributions ----------
elif page == "Feature Distributions":
    st.title("📈 Feature Distributions")
    st.markdown("---")

    n_features = len(feature_cols)
    n_cols = 4
    n_rows = int(np.ceil(n_features / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
    axes = axes.flatten()
    palette = sns.color_palette("tab10")

    for i, col in enumerate(feature_cols):
        axes[i].hist(filtered_df[col], bins=30, color=palette[i % len(palette)],
                     edgecolor="black", alpha=0.7)
        axes[i].set_title(f"{col} Distribution", fontweight="bold", fontsize=12)
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel("Frequency", fontsize=10)
        axes[i].grid(axis="y", alpha=0.3, linestyle="--")
        axes[i].axvline(filtered_df[col].mean(), color="red", linestyle="--",
                        linewidth=1.5, label=f"Mean: {filtered_df[col].mean():.1f}")
        axes[i].axvline(filtered_df[col].median(), color="green", linestyle="--",
                        linewidth=1.5, label=f"Median: {filtered_df[col].median():.1f}")
        axes[i].legend(fontsize=8, loc="upper right")

    for j in range(n_features, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature Distributions (All 16 Features)", fontsize=18, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    st.pyplot(fig, use_container_width=True)

# ---------- Page: Correlation Analysis ----------
elif page == "Correlation Analysis":
    st.title("🔗 Correlation Analysis")
    st.markdown("---")

    tab1, tab2 = st.tabs(["Correlation Heatmap", "Correlation with Target"])

    with tab1:
        st.subheader("Feature Correlation Matrix")
        fig, ax = plt.subplots(figsize=(14, 12))
        corr = filtered_df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=False, cmap="RdBu_r", center=0,
                    square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                    fmt=".2f", ax=ax)
        ax.set_title("Feature Correlation Matrix", fontsize=18, fontweight="bold", pad=20)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

    with tab2:
        st.subheader("Feature Correlation with Target (y)")
        target_corr = filtered_df.corr()[target_col].drop(target_col).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(10, 8))
        colors_bar = ["#d73027" if v < 0 else "#1a9850" for v in target_corr.values]
        bars = ax.barh(target_corr.index, target_corr.values, color=colors_bar,
                       edgecolor="black", linewidth=1)
        ax.set_title("Feature Correlation with Target (y)", fontsize=16, fontweight="bold", pad=15)
        ax.set_xlabel("Correlation Coefficient", fontsize=12)
        ax.set_ylabel("Features", fontsize=12)
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        for bar in bars:
            width = bar.get_width()
            ax.text(width + (0.01 if width >= 0 else -0.01),
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{width:.2f}", va="center",
                    ha="left" if width >= 0 else "right",
                    fontweight="bold", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("Top Correlated Features Table")
        top_corr = pd.DataFrame({
            "Feature": target_corr.index,
            "Correlation": target_corr.values.round(4),
        }).sort_values("Correlation", key=abs, ascending=False)
        st.dataframe(top_corr, use_container_width=True, hide_index=True)

# ---------- Page: Box & Violin Plots ----------
elif page == "Box & Violin Plots":
    st.title("📦 Box & Violin Plots by Class")
    st.markdown("---")

    tab1, tab2 = st.tabs(["Box Plots", "Violin Plots"])

    with tab1:
        st.subheader("Box Plots by Patient Class")
        n_features = len(feature_cols)
        n_cols = 4
        n_rows = int(np.ceil(n_features / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
        axes = axes.flatten()

        for i, col in enumerate(feature_cols):
            sns.boxplot(x=target_col, y=col, data=filtered_df, ax=axes[i], palette="Set3")
            axes[i].set_title(f"{col} by Class", fontweight="bold", fontsize=12)
            axes[i].set_xlabel("Class (y)", fontsize=10)
            axes[i].set_ylabel(col, fontsize=10)
            axes[i].grid(axis="y", alpha=0.3, linestyle="--")

        for j in range(n_features, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("Feature Box Plots by Patient Class", fontsize=18, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        st.pyplot(fig, use_container_width=True)

    with tab2:
        st.subheader("Violin Plots (Top 8 Features by Correlation)")
        target_corr = filtered_df.corr()[target_col].drop(target_col).abs().sort_values(ascending=False)
        top_features = target_corr.head(8).index.tolist()

        n_top = len(top_features)
        n_cols_v = 4
        n_rows_v = int(np.ceil(n_top / n_cols_v))

        fig, axes = plt.subplots(n_rows_v, n_cols_v, figsize=(20, 5 * n_rows_v))
        axes = axes.flatten()

        for i, col in enumerate(top_features):
            sns.violinplot(x=target_col, y=col, data=filtered_df, ax=axes[i],
                           palette="Set2", cut=0)
            axes[i].set_title(f"{col} by Class", fontweight="bold", fontsize=12)
            axes[i].set_xlabel("Class (y)", fontsize=10)
            axes[i].set_ylabel(col, fontsize=10)
            axes[i].grid(axis="y", alpha=0.3, linestyle="--")

        for j in range(n_top, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("Top 8 Features - Violin Plots by Class", fontsize=18,
                     fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        st.pyplot(fig, use_container_width=True)

# ---------- Page: Patient Time-Series ----------
elif page == "Patient Time-Series":
    st.title("⏱️ Patient Time-Series Profiles")
    st.markdown("---")

    tab1, tab2 = st.tabs(["Sample Patients", "Average Profile by Class"])

    with tab1:
        st.subheader("Sample Patient Feature Traces by Class")
        n_samples_per_class = st.slider("Samples per class", 1, 5, 3)

        fig, axes = plt.subplots(n_samples_per_class, 4, figsize=(20, 10))
        axes = axes.flatten()

        palette = sns.color_palette("tab10")
        sample_idx = 0

        for cls in sorted(filtered_df[target_col].unique()):
            class_rows = filtered_df[filtered_df[target_col] == cls]
            samples = class_rows.sample(n=min(n_samples_per_class, len(class_rows)),
                                        random_state=42)
            for _, row in samples.iterrows():
                if sample_idx >= len(axes):
                    break
                feature_values = [row[col] for col in feature_cols]
                ax = axes[sample_idx]
                ax.plot(range(1, 17), feature_values, marker="o", linewidth=2,
                        markersize=4, color=palette[cls % len(palette)],
                        label=f"Class {cls}")
                ax.set_title(f"Class {cls} - Sample {list(class_rows.index).index(row.name) + 1}",
                             fontweight="bold", fontsize=11)
                ax.set_xlabel("Feature", fontsize=9)
                ax.set_ylabel("Value", fontsize=9)
                ax.set_xticks(range(1, 17))
                ax.set_xticklabels([f"X{i}" for i in range(1, 17)], rotation=45, fontsize=8)
                ax.grid(alpha=0.3, linestyle="--")
                ax.legend(fontsize=9)
                sample_idx += 1

        for j in range(sample_idx, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("Time-Series Feature Traces - Sample Patients by Class",
                     fontsize=18, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        st.pyplot(fig, use_container_width=True)

    with tab2:
        st.subheader("Average Feature Profile by Patient Class")
        fig, ax = plt.subplots(figsize=(14, 8))
        palette = sns.color_palette("tab10")

        for cls in sorted(filtered_df[target_col].unique()):
            class_rows = filtered_df[filtered_df[target_col] == cls]
            mean_values = [class_rows[col].mean() for col in feature_cols]
            ax.plot(range(1, 17), mean_values, marker="o", linewidth=3, markersize=6,
                    label=f"Class {cls} (n={len(class_rows)})",
                    color=palette[cls % len(palette)])

        ax.set_title("Average Feature Profile by Patient Class",
                     fontsize=16, fontweight="bold", pad=15)
        ax.set_xlabel("Feature", fontsize=12)
        ax.set_ylabel("Mean Value", fontsize=12)
        ax.set_xticks(range(1, 17))
        ax.set_xticklabels([f"X{i}" for i in range(1, 17)], rotation=45)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(loc="best", fontsize=11)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

# ---------- Page: Outlier Detection ----------
elif page == "Outlier Detection":
    st.title("⚠️ Outlier Detection")
    st.markdown("---")

    st.subheader("Outlier Count per Feature (IQR Method)")

    outlier_counts = {}
    for col in feature_cols:
        Q1 = filtered_df[col].quantile(0.25)
        Q3 = filtered_df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = ((filtered_df[col] < lower) | (filtered_df[col] > upper)).sum()
        outlier_counts[col] = outliers

    outlier_series = pd.Series(outlier_counts).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors_out = ["#d73027" if v > 0 else "#1a9850" for v in outlier_series.values]
    bars = ax.bar(outlier_series.index, outlier_series.values, color=colors_out,
                  edgecolor="black", linewidth=1)
    ax.set_title("Outlier Count per Feature (IQR Method)", fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Feature", fontsize=12)
    ax.set_ylabel("Number of Outliers", fontsize=12)
    ax.set_xticklabels(outlier_series.index, rotation=45)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    max_val = max(outlier_series.values) if len(outlier_series) else 1
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width() / 2.0, height + max_val * 0.02,
                    f"{int(height)}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Outlier Summary Table")
    outlier_df = pd.DataFrame({
        "Feature": outlier_series.index,
        "Outlier Count": outlier_series.values,
    })
    st.dataframe(outlier_df, use_container_width=True, hide_index=True)

# ---------- Page: Patient Explorer ----------
elif page == "Patient Explorer":
    st.title("🔍 Patient Explorer")
    st.markdown("---")

    st.subheader("Browse Individual Patient Records")

    class_filter = st.selectbox(
        "Filter by Class",
        options=["All"] + [str(c) for c in sorted(filtered_df[target_col].unique())],
    )

    if class_filter != "All":
        explorer_df = filtered_df[filtered_df[target_col] == int(class_filter)]
    else:
        explorer_df = filtered_df

    st.markdown(f"Showing {len(explorer_df):,} patients")

    # Pagination
    page_size = st.selectbox("Rows per page", [10, 25, 50, 100], index=1)
    total_pages = int(np.ceil(len(explorer_df) / page_size))
    page_num = st.number_input("Page", min_value=1, max_value=max(1, total_pages), value=1)

    start_idx = (page_num - 1) * page_size
    end_idx = min(start_idx + page_size, len(explorer_df))
    st.dataframe(explorer_df.iloc[start_idx:end_idx], use_container_width=True, height=400)

    st.markdown("---")

    st.subheader("Individual Patient Profile")
    patient_idx = st.number_input(
        "Select Patient Row Index",
        min_value=int(explorer_df.index.min()),
        max_value=int(explorer_df.index.max()),
        value=int(explorer_df.index.min()),
    )

    patient_row = df.loc[patient_idx]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("**Patient Details**")
        st.write(f"**Row Index:** {patient_idx}")
        st.write(f"**Class (y):** {patient_row[target_col]}")
        st.write("**Feature Values:**")
        for col in feature_cols:
            st.write(f"- {col}: {patient_row[col]}")

    with col2:
        st.markdown("**Feature Trace**")
        fig, ax = plt.subplots(figsize=(10, 5))
        feature_values = [patient_row[col] for col in feature_cols]
        ax.plot(range(1, 17), feature_values, marker="o", linewidth=2, markersize=6,
                color="steelblue")
        ax.set_title(f"Patient Row {patient_idx} - Class {patient_row[target_col]}",
                     fontweight="bold")
        ax.set_xlabel("Feature")
        ax.set_ylabel("Value")
        ax.set_xticks(range(1, 17))
        ax.set_xticklabels([f"X{i}" for i in range(1, 17)], rotation=45)
        ax.grid(alpha=0.3, linestyle="--")
        st.pyplot(fig, use_container_width=True)

# ---------- Footer ----------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Patient Dataset Analysis Dashboard | Built with Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
