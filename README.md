# 🚆 KomuterNLP: Indonesian App Review Sentiment & Topic Modeling

Dashboard analitik *end-to-end* berbasis **Classical Machine Learning & Statistical NLP** untuk menganalisis sentimen dan mengelompokkan keluhan pengguna aplikasi transportasi publik di Indonesia.

## 🎯 Latar Belakang Masalah
Ulasan aplikasi layanan publik di Indonesia didominasi oleh bahasa percakapan informal, singkatan, dan variasi ejaan (*slang* seperti `muter2`, `gabisa`, `ngaco`, `bgt`). Model NLP standar sering kali gagal menangkap konteks keluhan teknis tanpa tahap normalisasi teks yang disesuaikan dengan domain lokal.

## 🏗️ Metodologi & Pipeline NLP
1. **Indonesian Slang Normalization:** Pemetaan kosakata tidak baku dan pembersihan tanda baca sebelum proses ekstraksi fitur.
2. **Supervised Sentiment Classification (`TF-IDF + Logistic Regression`):** Mengubah teks menjadi vektor *Unigram & Bigram* TF-IDF lalu melatih model klasifikasi biner (`positif` vs `negatif`) dengan latensi rendah dan tanpa ketergantungan API berbayar.
3. **N-Gram Frequency Analysis (`CountVectorizer`):** Mengekstrak frasa keluhan dua kata (*bigram*) yang paling sering muncul pada ulasan bintang 1 dan 2.
4. **Unsupervised Topic Modeling (`NMF`):** Menggunakan *Non-Negative Matrix Factorization* pada matriks TF-IDF ulasan negatif untuk mengelompokkan akar masalah secara otomatis (misalnya kendala *QR gate*, performa *server*, dan akurasi jadwal).

## 📂 Struktur Proyek
```text
komuter-nlp-analytics/
├── data/
│   └── ulasan_krl.csv        # Dataset 150 ulasan aplikasi komuter berbahasa Indonesia
├── app.py                    # Dashboard analitik interaktif (Streamlit + Plotly)
├── model_evaluation.py       # Skrip evaluasi metrik klasifikasi (Precision, Recall, F1)
├── fetch_data.py             # Skrip opsional scraping ulasan publik Google Play Store
├── requirements.txt          # Daftar pustaka Python
├── LINKEDIN_POST.md          # Draf publikasi portofolio di LinkedIn
└── README.md                 # Dokumentasi proyek
```

## 🚀 Cara Menjalankan di Lokal
1. Instal seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. (Opsional) Evaluasi performa model di terminal:
   ```bash
   python model_evaluation.py
   ```
3. Jalankan dashboard Streamlit:
   ```bash
   streamlit run app.py
   ```
