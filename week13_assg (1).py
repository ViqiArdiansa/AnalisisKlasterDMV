import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score,
    calinski_harabasz_score, pairwise_distances
)

from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes


# ---------------------------------------------------------------------------
# K-Medoids implementasi mandiri (NumPy)
# Menggantikan sklearn_extra.cluster.KMedoids yang tidak kompatibel dengan
# Python 3.12+ karena memakai modul distutils yang sudah dihapus.
# ---------------------------------------------------------------------------
def run_kmedoids(dist, k, max_iter=100, random_state=42):
    """K-Medoids (alternating/Voronoi iteration) pada matriks jarak.

    Inisialisasi k-medoids++. Mengembalikan array indeks medoid.
    """
    rng = np.random.RandomState(random_state)
    n = dist.shape[0]

    # Inisialisasi k-medoids++
    medoids = [int(rng.randint(n))]
    for _ in range(1, k):
        d = dist[:, medoids].min(axis=1) ** 2
        total = d.sum()
        if total == 0:
            candidates = np.setdiff1d(np.arange(n), medoids)
            medoids.append(int(rng.choice(candidates)))
        else:
            medoids.append(int(rng.choice(n, p=d / total)))
    medoids = np.array(medoids)

    for _ in range(max_iter):
        assign = dist[:, medoids].argmin(axis=1)
        new_medoids = medoids.copy()
        for j in range(k):
            members = np.where(assign == j)[0]
            if len(members) == 0:
                continue
            within = dist[np.ix_(members, members)].sum(axis=1)
            new_medoids[j] = members[within.argmin()]
        if np.array_equal(np.sort(new_medoids), np.sort(medoids)):
            break
        medoids = new_medoids
    return medoids


def encode_categorical(df_cat):
    """Ubah kolom kategorik (string) menjadi kode integer untuk jarak Hamming."""
    return df_cat.apply(lambda s: s.astype("category").cat.codes).to_numpy()


st.set_page_config(
    page_title="Telco Customer Segmentation",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Analisis Klaster Pelanggan Telco")
st.caption("Perbandingan K-Means, K-Medoids, K-Modes, dan K-Prototypes")

st.sidebar.header("Pengaturan Analisis")
uploaded_file = st.sidebar.file_uploader("Upload dataset CSV", type=["csv"])

if uploaded_file is None:
    st.info("Silakan upload dataset Telco Customer Churn dalam format CSV.")
    st.markdown("""
    **Kolom yang diharapkan:** `customerID`, `gender`, `SeniorCitizen`,
    `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`,
    `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`,
    `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`,
    `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`,
    dan `Churn`.
    """)
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"File tidak dapat dibaca: {e}")
    st.stop()

df = raw_df.copy()

st.subheader("1. Data Understanding")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Observasi", f"{len(df):,}")
c2.metric("Jumlah Variabel", len(df.columns))
c3.metric("Missing Values", int(df.isna().sum().sum()))

with st.expander("Lihat data", expanded=True):
    st.dataframe(df.head(10), width="stretch")

with st.expander("Ringkasan tipe data dan missing values"):
    info_df = pd.DataFrame({
        "Tipe Data": df.dtypes.astype(str),
        "Non-Null": df.notna().sum(),
        "Missing": df.isna().sum(),
        "Missing (%)": (df.isna().mean() * 100).round(2)
    })
    st.dataframe(info_df, width="stretch")

# Validasi kolom inti
required = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn"
]
missing_cols = [c for c in required if c not in df.columns]
if missing_cols:
    st.error(f"Kolom wajib tidak ditemukan: {missing_cols}")
    st.stop()

if len(df) < 10:
    st.error("Jumlah observasi terlalu sedikit untuk dianalisis.")
    st.stop()

# Preprocessing
st.subheader("2. Preprocessing")
if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
target = df["Churn"].astype(str) if "Churn" in df.columns else None

# Churn tidak dipakai dalam pembentukan cluster
feature_df = df.drop(columns=["Churn"], errors="ignore").copy()
num_cols = [c for c in num_cols if c in feature_df.columns]
cat_cols = [c for c in feature_df.columns if c not in num_cols]

for col in num_cols:
    feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce")
    feature_df[col] = feature_df[col].fillna(feature_df[col].median())

for col in cat_cols:
    feature_df[col] = feature_df[col].astype("object")
    feature_df[col] = feature_df[col].where(feature_df[col].notna(), "Unknown")
    feature_df[col] = feature_df[col].astype(str)

if not num_cols and not cat_cols:
    st.error("Tidak ada variabel yang dapat digunakan untuk clustering.")
    st.stop()

st.success(
    f"Preprocessing selesai. Variabel numerik: {len(num_cols)} | "
    f"Variabel kategorik: {len(cat_cols)}"
)
with st.expander("Daftar variabel yang digunakan"):
    st.write("**Numerik/metrik:**", num_cols)
    st.write("**Kategorik/non-metrik:**", cat_cols)
    st.write("Variabel Churn tidak digunakan untuk membentuk cluster; "
             "Churn hanya digunakan untuk interpretasi setelah clustering.")

# Siapkan data
X_num = feature_df[num_cols].copy() if num_cols else pd.DataFrame(index=feature_df.index)
X_cat = feature_df[cat_cols].astype(str).copy() if cat_cols else pd.DataFrame(index=feature_df.index)

if num_cols:
    scaler = StandardScaler()
    X_num_scaled = pd.DataFrame(
        scaler.fit_transform(X_num),
        columns=num_cols,
        index=feature_df.index
    )
else:
    X_num_scaled = pd.DataFrame(index=feature_df.index)

st.sidebar.divider()
method = st.sidebar.selectbox(
    "Pilih metode clustering",
    ["K-Means", "K-Medoids", "K-Modes", "K-Prototypes"]
)
k = st.sidebar.slider("Jumlah cluster (k)", 2, 10, 3)

# Slider sampel dibuat aman untuk dataset kecil
if len(df) > 300:
    sample_size = st.sidebar.slider(
        "Ukuran sampel evaluasi",
        min_value=300, max_value=min(3000, len(df)),
        value=min(1500, len(df)), step=100
    )
else:
    sample_size = len(df)
random_state = 42

st.subheader("3. Pengaturan Clustering")
st.write(f"**Metode:** {method}  |  **Jumlah cluster:** {k}")

if method in ["K-Means", "K-Medoids"] and not num_cols:
    st.error(f"{method} membutuhkan variabel numerik.")
    st.stop()
if method == "K-Modes" and not cat_cols:
    st.error("K-Modes membutuhkan variabel kategorik.")
    st.stop()
if method == "K-Prototypes" and (not num_cols or not cat_cols):
    st.error("K-Prototypes membutuhkan variabel numerik dan kategorik.")
    st.stop()

run = st.button("🚀 Jalankan Clustering", type="primary", width="stretch")

if run:
    labels = None
    model = None
    with st.spinner(f"Menjalankan {method}..."):
        try:
            n = len(feature_df)
            rng = np.random.RandomState(random_state)
            sample_idx = np.sort(rng.choice(n, size=min(sample_size, n), replace=False))

            if method == "K-Means":
                model = KMeans(
                    n_clusters=k, init="k-means++",
                    n_init=10, random_state=random_state
                )
                labels = model.fit_predict(X_num_scaled)

            elif method == "K-Medoids":
                # Fit pada sampel agar matriks jarak tidak terlalu besar.
                X_sample = X_num_scaled.iloc[sample_idx].to_numpy()
                dist_sample = pairwise_distances(X_sample, metric="euclidean")

                medoid_idx = run_kmedoids(
                    dist_sample, k, random_state=random_state
                )
                medoids = X_sample[medoid_idx]

                # Assign seluruh observasi ke medoid terdekat.
                labels = pairwise_distances(
                    X_num_scaled.to_numpy(), medoids
                ).argmin(axis=1)
                model = medoid_idx

            elif method == "K-Modes":
                model = KModes(
                    n_clusters=k, init="Huang",
                    n_init=3, max_iter=100,
                    random_state=random_state
                )
                labels = model.fit_predict(X_cat.to_numpy())

            else:  # K-Prototypes
                mixed = pd.concat(
                    [X_num_scaled.reset_index(drop=True),
                     X_cat.reset_index(drop=True)],
                    axis=1
                )
                cat_indices = list(range(len(num_cols), len(num_cols) + len(cat_cols)))
                model = KPrototypes(
                    n_clusters=k, init="Cao",
                    n_init=3, max_iter=100,
                    random_state=random_state, verbose=0
                )
                labels = model.fit_predict(
                    mixed.to_numpy(), categorical=cat_indices
                )

            labels = np.asarray(labels)

            result_df = raw_df.copy()
            result_df["Cluster"] = labels

            st.session_state["cluster_result"] = result_df
            st.session_state["cluster_labels"] = labels
            st.session_state["cluster_method"] = method
            st.session_state["cluster_k"] = k
            st.session_state["cluster_model"] = model
            st.session_state["feature_df"] = feature_df
            st.session_state["num_cols"] = num_cols
            st.session_state["cat_cols"] = cat_cols
            st.session_state["X_num_scaled"] = X_num_scaled
            st.session_state["X_cat"] = X_cat
            st.session_state["sample_idx"] = sample_idx
            st.session_state["target"] = target
            st.success("Clustering berhasil dijalankan!")
        except Exception as e:
            st.exception(e)

if "cluster_result" not in st.session_state:
    st.info("Atur metode dan jumlah cluster pada sidebar, lalu klik **Jalankan Clustering**.")
    st.stop()

result_df = st.session_state["cluster_result"]
labels = st.session_state["cluster_labels"]
method_used = st.session_state["cluster_method"]
feature_df = st.session_state["feature_df"]
num_cols = st.session_state["num_cols"]
cat_cols = st.session_state["cat_cols"]
X_num_scaled = st.session_state["X_num_scaled"]
X_cat = st.session_state["X_cat"]
sample_idx = st.session_state["sample_idx"]
target = st.session_state["target"]

st.subheader("4. Hasil Clustering")
counts = pd.Series(labels).value_counts().sort_index()
m1, m2, m3 = st.columns(3)
m1.metric("Jumlah Cluster", len(counts))
m2.metric("Jumlah Data", f"{len(labels):,}")
m3.metric("Cluster Terbesar", f"{counts.max():,}")

col_a, col_b = st.columns([1, 1])
with col_a:
    st.write("**Jumlah anggota setiap cluster**")
    st.dataframe(
        counts.rename_axis("Cluster").reset_index(name="Jumlah Pelanggan"),
        width="stretch"
    )
with col_b:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Jumlah pelanggan")
    ax.set_title("Distribusi Anggota Cluster")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("5. Evaluasi Clustering")
st.caption("Silhouette dihitung pada sampel agar penggunaan memori lebih terkendali.")
try:
    sample_labels = np.asarray(labels)[sample_idx]
    if len(np.unique(sample_labels)) < 2 or len(np.unique(sample_labels)) >= len(sample_labels):
        raise ValueError("Jumlah cluster pada sampel tidak memenuhi syarat evaluasi.")

    if method_used in ["K-Means", "K-Medoids"]:
        eval_data = X_num_scaled.iloc[sample_idx].to_numpy()
        sil = silhouette_score(eval_data, sample_labels, metric="euclidean")
        dbi = davies_bouldin_score(eval_data, sample_labels)
        chi = calinski_harabasz_score(eval_data, sample_labels)
        eval_table = pd.DataFrame([{
            "Metode": method_used,
            "Silhouette": sil,
            "Davies-Bouldin": dbi,
            "Calinski-Harabasz": chi
        }])
    else:
        # Kolom kategorik di-encode ke kode integer agar jarak Hamming
        # dapat dihitung (sklearn tidak menerima array string).
        cat_codes = encode_categorical(X_cat.iloc[sample_idx])
        if method_used == "K-Modes":
            dist = pairwise_distances(cat_codes, metric="hamming")
        else:
            # Jarak campuran: Euclidean numerik + gamma x proporsi mismatch kategorik
            num_sample = X_num_scaled.iloc[sample_idx].to_numpy()
            d_num = pairwise_distances(num_sample, metric="euclidean")
            d_cat = pairwise_distances(cat_codes, metric="hamming")
            gamma = getattr(st.session_state["cluster_model"], "gamma", None)
            if gamma is None:
                gamma = 0.5 * np.mean(np.std(num_sample, axis=0))
            dist = d_num + gamma * d_cat
        sil = silhouette_score(dist, sample_labels, metric="precomputed")
        eval_table = pd.DataFrame([{
            "Metode": method_used,
            "Silhouette": sil,
            "Davies-Bouldin": np.nan,
            "Calinski-Harabasz": np.nan
        }])

    st.dataframe(eval_table.round(4), width="stretch")
    st.caption(
        "DBI dan CH ditampilkan untuk metode numerik. Untuk K-Modes dan "
        "K-Prototypes, Silhouette menggunakan matriks jarak yang sesuai."
    )
except Exception as e:
    st.warning(f"Evaluasi tidak dapat dihitung: {e}")

st.subheader("6. Visualisasi Cluster")
if num_cols:
    try:
        pca = PCA(n_components=2)
        coords = pca.fit_transform(X_num_scaled)
        plot_df = pd.DataFrame({
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "Cluster": np.asarray(labels).astype(str)
        })
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            data=plot_df.sample(min(3000, len(plot_df)), random_state=42),
            x="PC1", y="PC2", hue="Cluster",
            palette="Set2", s=30, alpha=0.7, ax=ax
        )
        ax.set_title(f"Visualisasi {method_used} menggunakan PCA")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "PCA hanya menggunakan variabel numerik. Untuk K-Modes dan "
            "K-Prototypes, visualisasi ini merupakan proyeksi numerik, "
            "bukan representasi penuh seluruh variabel kategorik."
        )
    except Exception as e:
        st.warning(f"Visualisasi PCA tidak tersedia: {e}")
else:
    st.info("PCA tidak dapat dibuat karena tidak ada variabel numerik.")

st.subheader("7. Interpretasi Karakteristik Cluster")
clustered_features = feature_df.copy()
clustered_features["Cluster"] = labels

if num_cols:
    st.write("**Rata-rata variabel numerik per cluster**")
    st.dataframe(
        clustered_features.groupby("Cluster")[num_cols].mean().round(2),
        width="stretch"
    )
if cat_cols:
    st.write("**Modus variabel kategorik per cluster**")
    cat_mode = clustered_features.groupby("Cluster")[cat_cols].agg(
        lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"
    )
    st.dataframe(cat_mode, width="stretch")

st.subheader("8. Analisis Churn per Cluster")
if "Churn" in raw_df.columns:
    churn_df = pd.DataFrame({
        "Cluster": labels,
        "Churn": raw_df["Churn"].astype(str).values
    })
    churn_pct = pd.crosstab(
        churn_df["Cluster"], churn_df["Churn"], normalize="index"
    ) * 100
    st.write("**Persentase status churn dalam setiap cluster**")
    st.dataframe(churn_pct.round(2), width="stretch")

    fig, ax = plt.subplots(figsize=(8, 5))
    churn_pct.plot(kind="bar", stacked=True, ax=ax)
    ax.set_ylabel("Persentase (%)")
    ax.set_xlabel("Cluster")
    ax.set_title("Proporsi Churn per Cluster")
    ax.legend(title="Churn")
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Kolom Churn tidak ditemukan. Analisis churn dilewati.")

st.subheader("9. Download Hasil")
csv = result_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download hasil clustering (CSV)",
    data=csv,
    file_name=f"hasil_{method_used.lower().replace('-', '_')}.csv",
    mime="text/csv",
    width="stretch"
)

with st.expander("Lihat seluruh hasil clustering"):
    st.dataframe(result_df, width="stretch")
