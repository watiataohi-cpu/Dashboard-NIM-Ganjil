
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Dashboard Titanic",
    page_icon="🚢",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0B1220;
}
h1, h2, h3, p {
    color: white;
}
div[data-testid="stMetric"] {
    background-color: #111A2B;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #2F80FF;
}
</style>
""", unsafe_allow_html=True)

sns.set_theme(style="darkgrid")

@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
    data = pd.read_csv(url)
    return data

df = load_data()

st.title("🚢 DASHBOARD ANALISIS DATA TITANIC")
st.caption("Praktikum 9 Pengantar Sains Data")

st.sidebar.header("Filter Data")

sex_options = sorted(df["sex"].dropna().unique())
class_options = sorted(df["pclass"].dropna().unique())
embarked_options = sorted(df["embarked"].dropna().unique())

selected_sex = st.sidebar.multiselect(
    "Jenis Kelamin",
    sex_options,
    default=sex_options
)

selected_class = st.sidebar.multiselect(
    "Kelas Penumpang",
    class_options,
    default=class_options
)

selected_embarked = st.sidebar.multiselect(
    "Pelabuhan Keberangkatan",
    embarked_options,
    default=embarked_options
)

df_filtered = df[
    (df["sex"].isin(selected_sex)) &
    (df["pclass"].isin(selected_class)) &
    (df["embarked"].isin(selected_embarked))
].copy()

if df_filtered.empty:
    st.warning("Tidak ada data yang sesuai dengan filter. Silakan pilih filter lain.")
    st.stop()

st.subheader("KPI Card")

col1, col2, col3, col4 = st.columns(4)

jumlah_penumpang = len(df_filtered)
jumlah_selamat = df_filtered["survived"].sum()
persentase_selamat = df_filtered["survived"].mean() * 100
rata_usia = df_filtered["age"].mean()

with col1:
    st.metric("Jumlah Penumpang", f"{jumlah_penumpang:,}")

with col2:
    st.metric("Jumlah Selamat", f"{jumlah_selamat:,.0f}")

with col3:
    st.metric("Persentase Selamat", f"{persentase_selamat:.2f}%")

with col4:
    st.metric("Rata Rata Usia", f"{rata_usia:.2f} Tahun")

st.markdown("---")

st.subheader("1. Graph Boxplot")

fig1, ax1 = plt.subplots(figsize=(8, 4))

sns.boxplot(
    data=df_filtered,
    x="pclass",
    y="age",
    hue="pclass",
    palette="Blues",
    legend=False,
    ax=ax1
)

ax1.set_title("Distribusi Usia Berdasarkan Kelas Penumpang")
ax1.set_xlabel("Kelas Penumpang")
ax1.set_ylabel("Usia")

st.pyplot(fig1)
plt.close(fig1)

st.markdown("---")

st.subheader("2. Graph Barplot")

bar_data = (
    df_filtered.groupby("sex", observed=True)["survived"]
    .mean()
    .reset_index()
)

bar_data["survived"] = bar_data["survived"] * 100

fig2, ax2 = plt.subplots(figsize=(8, 4))

sns.barplot(
    data=bar_data,
    x="sex",
    y="survived",
    hue="sex",
    palette="Blues",
    legend=False,
    ax=ax2
)

ax2.set_title("Persentase Penumpang Selamat Berdasarkan Jenis Kelamin")
ax2.set_xlabel("Jenis Kelamin")
ax2.set_ylabel("Persentase Selamat (%)")

st.pyplot(fig2)
plt.close(fig2)

st.markdown("---")

st.subheader("3. Graph Pie Chart")

pie_data = df_filtered["survived"].value_counts().reindex(
    [0, 1],
    fill_value=0
)

fig3, ax3 = plt.subplots(figsize=(6, 5))

ax3.pie(
    pie_data,
    labels=["Tidak Selamat", "Selamat"],
    autopct="%1.1f%%",
    startangle=90,
    colors=["#F2994A", "#2F80FF"],
    explode=(0, 0.05)
)

ax3.set_title("Proporsi Status Keselamatan Penumpang")

st.pyplot(fig3)
plt.close(fig3)

st.markdown("---")

st.subheader("4. Graph Histogram")

fig4, ax4 = plt.subplots(figsize=(8, 4))

sns.histplot(
    data=df_filtered,
    x="age",
    bins=20,
    kde=True,
    color="#2F80FF",
    ax=ax4
)

ax4.set_title("Distribusi Usia Penumpang Titanic")
ax4.set_xlabel("Usia")
ax4.set_ylabel("Frekuensi")

st.pyplot(fig4)
plt.close(fig4)

st.markdown("---")

st.subheader("5. Graph Heatmap")

kolom_numerik = [
    "survived",
    "pclass",
    "age",
    "sibsp",
    "parch",
    "fare"
]

korelasi = df_filtered[kolom_numerik].corr()

fig5, ax5 = plt.subplots(figsize=(9, 6))

sns.heatmap(
    korelasi,
    annot=True,
    cmap="Blues",
    fmt=".2f",
    linewidths=0.5,
    ax=ax5
)

ax5.set_title("Heatmap Korelasi Antarvariabel")

st.pyplot(fig5)
plt.close(fig5)

st.markdown("---")

st.subheader("6. View Dataset")

st.write("Jumlah data setelah filter:", len(df_filtered))

with st.expander("Lihat Dataset Titanic"):
    st.dataframe(
        df_filtered,
        use_container_width=True
    )

st.success("Dashboard Analisis Titanic berhasil ditampilkan.")
