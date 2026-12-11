import re
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import NMF
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Konfigurasi Halaman
st.set_page_config(
    page_title="KomuterNLP - Sentiment & Topic Modeling",
    layout="wide"
)

# Kamus Normalisasi Bahasa Gaul & Singkatan Indonesia
SLANG_DICT = {
    "bgt": "banget", "skrg": "sekarang", "ga": "tidak", "gak": "tidak",
    "gabisa": "tidak bisa", "ngaco": "tidak akurat", "min": "admin",
    "cs": "customer service", "yg": "yang", "udah": "sudah",
    "muter2": "loading lama", "masuk2": "masuk", "mulu": "terus",
    "hp": "ponsel", "eh": "", "nya": "", "cepet": "cepat",
    "sampe": "sampai", "kesel": "kesal", "benerin": "perbaiki"
}

STOPWORDS_ID = [
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan",
    "pada", "adalah", "saya", "aku", "kamu", "dia", "mereka", "kita",
    "bisa", "ada", "tidak", "buat", "kalau", "pas", "aja", "saja",
    "lagi", "mau", "jadi", "sama", "tapi", "karena", "biar", "padahal",
    "udah", "sudah", "belum", "masih", "terus", "banget", "sekali",
    "tiap", "hari", "tolong", "admin", "aplikasi", "kereta", "krl"
]

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = text.split()
    normalized = [SLANG_DICT.get(w, w) for w in words]
    return " ".join(normalized).strip()

@st.cache_data
def load_data():
    df = pd.read_csv("data/ulasan_krl.csv")
    df["clean_ulasan"] = df["ulasan"].apply(clean_text)
    return df

@st.cache_resource
def train_sentiment_model(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_ulasan"], df["sentimen"], test_size=0.2, random_state=42, stratify=df["sentimen"]
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1500)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(random_state=42)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    return vectorizer, model, acc

def extract_top_ngrams(texts: pd.Series, ngram_range=(2, 2), top_n=10) -> pd.DataFrame:
    vec = CountVectorizer(ngram_range=ngram_range, stop_words=STOPWORDS_ID)
    matrix = vec.fit_transform(texts)
    counts = matrix.sum(axis=0).A1
    vocab = vec.get_feature_names_out()
    df_ngram = pd.DataFrame({"Frasa Keluhan": vocab, "Frekuensi": counts})
    return df_ngram.sort_values("Frekuensi", ascending=False).head(top_n)

def extract_topics_nmf(texts: pd.Series, n_topics=3, n_top_words=5):
    tfidf = TfidfVectorizer(max_features=800, stop_words=STOPWORDS_ID, ngram_range=(1, 2))
    dtm = tfidf.fit_transform(texts)
    nmf = NMF(n_components=n_topics, random_state=42, init="nndsvda")
    nmf.fit(dtm)
    feature_names = tfidf.get_feature_names_out()

    topics = []
    for idx, topic in enumerate(nmf.components_):
        top_indices = topic.argsort()[:-n_top_words - 1:-1]
        keywords = [feature_names[i] for i in top_indices]
        topics.append({
            "topik_id": idx + 1,
            "keywords": ", ".join(keywords)
        })
    return topics

# --- UI UTAMA ---

# Sidebar untuk Uji Coba Real-Time
with st.sidebar:
    st.header("Simulator Prediksi Sentimen")
    st.caption("Uji model dengan kalimat bahasa gaul atau singkatan sehari-hari:")
    sample_input = st.text_area(
        "Masukkan ulasan:",
        "mau tap qr di gate malah error server, mana antrean panjang bgt"
    )
    predict_btn = st.button("Prediksi Sentimen", type="primary", use_container_width=True)

# Load Data & Train Model
df = load_data()
vectorizer, model, accuracy = train_sentiment_model(df)

if predict_btn and sample_input.strip():
    cleaned = clean_text(sample_input)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec).max() * 100
    st.sidebar.markdown(f"**Hasil Normalisasi:** `{cleaned}`")
    if pred == "positif":
        st.sidebar.success(f"**Prediksi:** POSITIF ({prob:.1f}%)")
    else:
        st.sidebar.error(f"**Prediksi:** NEGATIF ({prob:.1f}%)")

# Metrik Utama
col1, col2, col3, col4 = st.columns(4)
total_reviews = len(df)
neg_count = len(df[df["sentimen"] == "negatif"])
pos_count = len(df[df["sentimen"] == "positif"])

col1.metric("Total Ulasan Dianalisis", f"{total_reviews} Ulasan")
col2.metric("Sentimen Positif", f"{pos_count} ({pos_count/total_reviews*100:.0f}%)")
col3.metric("Sentimen Negatif", f"{neg_count} ({neg_count/total_reviews*100:.0f}%)")
col4.metric("Akurasi Model (Test Set)", f"{accuracy*100:.1f}%")

st.divider()

# Visualisasi Data
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Distribusi Sentimen Pengguna")
    fig_pie = px.pie(
        df, names="sentimen", color="sentimen",
        color_discrete_map={"positif": "#10B981", "negatif": "#EF4444"},
        hole=0.45
    )
    fig_pie.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=320)
    st.plotly_chart(fig_pie, use_container_width=True)

with chart_col2:
    st.subheader("Top 10 Frasa Keluhan (Bigram Analysis)")
    neg_df = df[df["sentimen"] == "negatif"]
    top_bigrams = extract_top_ngrams(neg_df["clean_ulasan"], ngram_range=(2, 2), top_n=10)
    fig_bar = px.bar(
        top_bigrams.sort_values("Frekuensi", ascending=True),
        x="Frekuensi", y="Frasa Keluhan", orientation="h",
        color="Frekuensi", color_continuous_scale="Reds"
    )
    fig_bar.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=320, showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# Bagian Topic Modeling NMF (Unsupervised ML)
st.subheader("Ekstraksi Klaster Keluhan Utama (NMF Topic Modeling)")
st.caption("Menggunakan algoritma Non-Negative Matrix Factorization (NMF) pada matriks TF-IDF ulasan negatif untuk mengelompokkan akar masalah secara otomatis:")

topics = extract_topics_nmf(neg_df["clean_ulasan"], n_topics=3, n_top_words=5)
topic_labels = [
    "Klaster 1: Kendala QR Gate & Tiket",
    "Klaster 2: Performa Server & Jam Sibuk",
    "Klaster 3: Akurasi Jadwal, GPS & Akun"
]

cols = st.columns(3)
for idx, t in enumerate(topics):
    with cols[idx]:
        st.info(f"**{topic_labels[idx]}**")
        st.write(f"**Kata Kunci Dominan:** `{t['keywords']}`")

with st.expander("Lihat Sampel Dataset Mentah & Hasil Normalisasi Slang"):
    st.dataframe(df[["tanggal", "rating", "ulasan", "clean_ulasan", "sentimen"]], use_container_width=True)
