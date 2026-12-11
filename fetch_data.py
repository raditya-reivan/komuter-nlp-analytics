import os
import pandas as pd
from google_play_scraper import reviews, Sort

def fetch_playstore_reviews(app_id="com.kai.kaiticketing", count=300):
    os.makedirs("data", exist_ok=True)
    print(f"Mengambil {count} ulasan terbaru untuk {app_id}...")
    result, _ = reviews(
        app_id,
        lang="id",
        country="id",
        sort=Sort.NEWEST,
        count=count
    )

    rows = []
    for r in result:
        if r["score"] == 3:
            continue
        rows.append({
            "tanggal": r["at"].strftime("%Y-%m-%d"),
            "rating": r["score"],
            "ulasan": r["content"].replace("\n", " "),
            "sentimen": "positif" if r["score"] >= 4 else "negatif"
        })

    df = pd.DataFrame(rows)
    df.to_csv("data/ulasan_krl.csv", index=False, encoding="utf-8")
    print(f"Berhasil menyimpan {len(df)} ulasan ke data/ulasan_krl.csv!")

if __name__ == "__main__":
    fetch_playstore_reviews()
