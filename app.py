import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from datetime import datetime

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

# ---------------- Page Config ----------------
st.set_page_config(page_title="Customer Segmentation", layout="wide")
sns.set_style("whitegrid")
pd.set_option("display.max_columns", None)

st.title("🧩 Customer Segmentation — Unsupervised Learning Dashboard")
st.caption("KMeans • Hierarchical (Agglomerative) • DBSCAN • PCA Visualization")

# ---------------- Data Loading ----------------
@st.cache_data
def load_data(file) -> pd.DataFrame:
    text = file.read().decode("utf-8")
    text = text.replace('"', '')
    df = pd.read_csv(io.StringIO(text), sep="\t")
    return df

st.sidebar.header("📂 Data")
uploaded = st.sidebar.file_uploader("Upload marketing_campaign.csv", type=["csv", "tsv", "txt"])

if uploaded is None:
    st.info("Upload `marketing_campaign.csv` from the sidebar to get started.")
    st.stop()

df = load_data(uploaded).copy()

# ---------------- Data Overview ----------------
st.header("1. Data Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Duplicate Rows", int(df.duplicated().sum()))

with st.expander("Preview raw data"):
    st.dataframe(df.head())

with st.expander("Audit report (dtypes, missing, unique)"):
    audit = pd.DataFrame({
        "Data Type": df.dtypes,
        "Missing Values": df.isnull().sum(),
        "Unique Values": df.nunique()
    })
    st.dataframe(audit)

# ---------------- Missing Values ----------------
st.header("2. Missing Value Handling")

missing_pct = (df["Income"].isnull().sum() / len(df)) * 100
st.write(f"**Income missing:** {missing_pct:.2f}%")

fig, ax = plt.subplots(figsize=(10, 4))
sns.histplot(df["Income"], bins=30, kde=True, ax=ax)
ax.set_title("Distribution of Income (before imputation)")
st.pyplot(fig)
plt.close(fig)

income_median = df["Income"].median()
df["Income"].fillna(income_median, inplace=True)
st.success(f"Filled missing Income with median: {income_median:,.0f}")

# ---------------- Feature Engineering ----------------
st.header("3. Feature Engineering")

current_year = datetime.now().year
df["Age"] = current_year - df["Year_Birth"]
df["Children"] = df["Kidhome"] + df["Teenhome"]

spending_cols = ["MntWines", "MntFruits", "MntMeatProducts",
                  "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
df["TotalSpend"] = df[spending_cols].sum(axis=1)

purchase_cols = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
df["TotalPurchases"] = df[purchase_cols].sum(axis=1)

df["OnlinePurchaseRatio"] = np.where(df["TotalPurchases"] == 0, 0,
                                      df["NumWebPurchases"] / df["TotalPurchases"])
df["OfflinePurchaseRatio"] = np.where(df["TotalPurchases"] == 0, 0,
                                       df["NumStorePurchases"] / df["TotalPurchases"])
df["AverageSpendPerPurchase"] = np.where(df["TotalPurchases"] == 0, 0,
                                          df["TotalSpend"] / df["TotalPurchases"])

drop_columns = [
    "ID", "Year_Birth", "Kidhome", "Teenhome", "Dt_Customer",
    "AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5",
    "Z_CostContact", "Z_Revenue"
]
df.drop(columns=[c for c in drop_columns if c in df.columns], inplace=True)

df["Marital_Status"] = df["Marital_Status"].replace({
    "Together": "Married", "Alone": "Single",
    "Divorced": "Previously Married", "Widow": "Previously Married",
    "YOLO": "Other", "Absurd": "Other"
})

education_mapping = {"Basic": 0, "2n Cycle": 1, "Graduation": 2, "Master": 3, "PhD": 4}
df["Education"] = df["Education"].map(education_mapping)

df = pd.get_dummies(df, columns=["Marital_Status"], drop_first=True, dtype=int)

st.write(f"Engineered features. Remaining columns: **{df.shape[1]}**")
with st.expander("Preview engineered data"):
    st.dataframe(df.head())

# ---------------- EDA ----------------
st.header("4. Exploratory Data Analysis")

eda_cols = st.columns(2)
plot_specs = [
    ("Income", "steelblue", "Distribution of Customer Income"),
    ("Age", "darkorange", "Age Distribution"),
    ("TotalSpend", "green", "Distribution of Customer Spending"),
    ("AverageSpendPerPurchase", "purple", "Average Spend Per Purchase"),
]
for i, (col, color, title) in enumerate(plot_specs):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(data=df, x=col, bins=30, kde=True, color=color, ax=ax)
    ax.set_title(title)
    eda_cols[i % 2].pyplot(fig)
    plt.close(fig)

with st.expander("Boxplots (outlier check)"):
    numerical_cols = ["Income", "Age", "Recency", "TotalSpend", "TotalPurchases",
                       "AverageSpendPerPurchase", "NumDealsPurchases", "NumWebVisitsMonth"]
    fig, axes = plt.subplots(3, 3, figsize=(15, 10))
    axes = axes.flatten()
    for i, col in enumerate(numerical_cols):
        sns.boxplot(y=df[col], color="skyblue", ax=axes[i])
        axes[i].set_title(col)
    for j in range(len(numerical_cols), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with st.expander("Correlation matrix"):
    fig, ax = plt.subplots(figsize=(14, 10))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

# ---------------- Scaling ----------------
st.header("5. Scaling")
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
scaled_df = pd.DataFrame(scaled_data, columns=df.columns)
scaled_df.index = df.index
st.write("Data scaled with `StandardScaler`.")

# ---------------- Clustering Config ----------------
st.header("6. Clustering")
st.sidebar.header("⚙️ Clustering Settings")
k_kmeans = st.sidebar.slider("KMeans: number of clusters", 2, 10, 3)
k_agg = st.sidebar.slider("Agglomerative: number of clusters", 2, 10, 3)
dbscan_eps = st.sidebar.slider("DBSCAN: eps", 0.5, 10.0, 2.5, 0.1)
dbscan_min_samples = st.sidebar.slider("DBSCAN: min_samples", 2, 30, 10)

tab_kmeans, tab_agg, tab_dbscan, tab_pca = st.tabs(
    ["KMeans", "Hierarchical", "DBSCAN", "PCA Comparison"]
)

# ---- KMeans ----
with tab_kmeans:
    st.subheader("Elbow Method")
    wcss = []
    for k in range(1, 11):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(scaled_df)
        wcss.append(model.inertia_)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, 11), wcss, marker="o", linewidth=2)
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("WCSS")
    ax.set_title("Elbow Method")
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Silhouette Analysis")
    scores = []
    for k in range(2, 11):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled_df)
        scores.append(silhouette_score(scaled_df, labels))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(2, 11), scores, marker="o", color="green")
    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Analysis")
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)

    kmeans = KMeans(n_clusters=k_kmeans, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_df)
    df["Cluster"] = clusters
    sil_k = silhouette_score(scaled_df, clusters)

    st.subheader(f"KMeans Result (k={k_kmeans})")
    st.write(f"Silhouette Score: **{sil_k:.3f}**")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(data=df, x="Cluster", palette="Set2", ax=ax)
    ax.set_title("Customer Distribution Across Clusters")
    st.pyplot(fig)
    plt.close(fig)

# ---- Agglomerative ----
with tab_agg:
    st.subheader("Dendrogram")
    linked = linkage(scaled_df, method="ward")
    fig, ax = plt.subplots(figsize=(15, 6))
    dendrogram(linked, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=10, ax=ax)
    ax.set_title("Hierarchical Clustering Dendrogram")
    ax.set_xlabel("Clusters")
    ax.set_ylabel("Euclidean Distance")
    st.pyplot(fig)
    plt.close(fig)

    agg = AgglomerativeClustering(n_clusters=k_agg, linkage="ward")
    agg_clusters = agg.fit_predict(scaled_df)
    df["AgglomerativeCluster"] = agg_clusters
    sil_agg = silhouette_score(scaled_df, agg_clusters)

    st.subheader(f"Agglomerative Result (k={k_agg})")
    st.write(f"Silhouette Score: **{sil_agg:.3f}**")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(data=df, x="AgglomerativeCluster", palette="Set2", ax=ax)
    ax.set_title("Agglomerative Cluster Distribution")
    st.pyplot(fig)
    plt.close(fig)

# ---- DBSCAN ----
with tab_dbscan:
    dbscan = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
    db_labels = dbscan.fit_predict(scaled_df)
    df["DBSCAN_Cluster"] = db_labels

    st.subheader(f"DBSCAN Result (eps={dbscan_eps}, min_samples={dbscan_min_samples})")
    st.write(pd.Series(db_labels).value_counts().sort_index())

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(x=df["DBSCAN_Cluster"], palette="Set2", ax=ax)
    ax.set_title("DBSCAN Cluster Distribution")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Customers")
    st.pyplot(fig)
    plt.close(fig)

    valid = df["DBSCAN_Cluster"] != -1
    if len(set(df.loc[valid, "DBSCAN_Cluster"])) > 1:
        sil_db = silhouette_score(scaled_df[valid], df.loc[valid, "DBSCAN_Cluster"])
        st.write(f"Silhouette Score: **{sil_db:.3f}**")
    else:
        st.warning("Silhouette Score cannot be computed (not enough clusters).")

# ---- PCA Comparison ----
with tab_pca:
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(scaled_df)
    viz_df = pd.DataFrame(pca_data, columns=["PC1", "PC2"])
    viz_df["KMeans"] = clusters
    viz_df["Hierarchical"] = agg_clusters
    viz_df["DBSCAN"] = db_labels

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    sns.scatterplot(data=viz_df, x="PC1", y="PC2", hue="KMeans", palette="Set1", ax=axes[0], s=60)
    axes[0].set_title("K-Means Clustering")

    sns.scatterplot(data=viz_df, x="PC1", y="PC2", hue="Hierarchical", palette="Set2", ax=axes[1], s=60)
    axes[1].set_title("Hierarchical Clustering")

    sns.scatterplot(data=viz_df, x="PC1", y="PC2", hue="DBSCAN", palette="Set3", ax=axes[2], s=60)
    axes[2].set_title("DBSCAN Clustering")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ---------------- Download ----------------
st.header("7. Export")
st.download_button(
    "⬇️ Download data with cluster labels (CSV)",
    df.to_csv(index=False).encode("utf-8"),
    file_name="segmented_customers.csv",
    mime="text/csv"
)