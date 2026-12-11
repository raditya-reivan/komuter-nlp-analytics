import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

SLANG_DICT = {
    "bgt": "banget", "skrg": "sekarang", "ga": "tidak", "gak": "tidak",
    "gabisa": "tidak bisa", "ngaco": "tidak akurat", "min": "admin",
    "cs": "customer service", "yg": "yang", "udah": "sudah",
    "muter2": "loading lama", "masuk2": "masuk", "mulu": "terus",
    "hp": "ponsel", "eh": "", "nya": "", "cepet": "cepat",
    "sampe": "sampai", "kesel": "kesal", "benerin": "perbaiki"
}

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = text.split()
    return " ".join([SLANG_DICT.get(w, w) for w in words]).strip()

df = pd.read_csv("data/ulasan_krl.csv")
df["clean_ulasan"] = df["ulasan"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_ulasan"], df["sentimen"], test_size=0.2, random_state=42, stratify=df["sentimen"]
)

vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1500)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(random_state=42)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)

print("=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))
print("=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))
