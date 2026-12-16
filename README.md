# E-Ticaret Yorumlarının Duygu Analizi ve Yorum Üretimi

Türkçe ürün yorumlarını inceleyen, duygusunu tahmin eden ve yeni yorum metni üreten Python projesi. Metin madenciliği dersi için birlikte hazırladık.

**Hazırlayanlar:** Esma Nur Cömert, İrem Nur Kaymaz

**Sunum:** [metinmadenciligisunum.pdf](metinmadenciligisunum.pdf)

## Neler var?

- **Kelime analizi:** Olumlu ve olumsuz yorumlarda en sık geçen kelimeler, TF-IDF skorları, ikili kelime grupları ve kelime bulutları
- **Duygu analizi:** TF-IDF ile Logistic Regression ve Naive Bayes karşılaştırması, ayrıca çift yönlü LSTM modeli
- **Olumsuzluk işleme:** "güzel değil" gibi ifadeler `notgüzel` biçiminde tek kelimeye çevrilir, böylece model olumsuzluğu ayrı bir kelime olarak görür
- **Metin üretimi:** Karakter düzeyinde çalışan GRU modeliyle olumlu veya olumsuz yorum üretme

## Yorum paneli

PyQt5 arayüzü ve Selenium ile hazırlanan panel. Kategori ve yıldız puanlarına göre yorum metni üretir.

![E-Ticaret Akıllı Yorum Paneli](docs/yorum-paneli.png)

## Kelime bulutları

| Olumlu yorumlar | Olumsuz yorumlar |
|---|---|
| ![Olumlu yorumlar](docs/kelime-bulutu-pozitif.png) | ![Olumsuz yorumlar](docs/kelime-bulutu-negatif.png) |

| Olumlu yorumlarda sık kelimeler | Olumsuz yorumlarda sık kelimeler |
|---|---|
| ![Olumlu kelime sıklıkları](docs/kelime-frekans-pozitif.png) | ![Olumsuz kelime sıklıkları](docs/kelime-frekans-negatif.png) |

> Kelime bulutu görsellerinde küfürler çıkarılmıştır.

## Sonuçlar

Veri setinde 19.023 yorum var: 13.729 olumlu, 5.294 olumsuz. Verinin %20'si test için ayrıldı.

| Model | Doğruluk | Olumsuz yorumları yakalama (recall) | Olumlu yorumları yakalama (recall) |
|---|---|---|---|
| Logistic Regression | %92,56 | %92 | %93 |
| Naive Bayes | %90,59 | %67 | %99 |
| Çift yönlü LSTM | %92,83 (doğrulama) | - | - |

Naive Bayes olumlu yorumlarda en yüksek yakalama oranına sahip. Logistic Regression iki sınıfta da dengeli sonuç veriyor.

## Dosyalar

| Dosya | Ne yapar? |
|---|---|
| `ai/preprocessing.py` | Temizlik, gereksiz kelimeler ve olumsuzluk işleme |
| `ai/text_mining.py` | Kelime analizi ve grafikler |
| `ai/sentiment_analysis.py` | Logistic Regression ve Naive Bayes |
| `ai/sentiment_ltsm.py`, `ai/predict_ltsm.py` | LSTM eğitimi ve tahmini |
| `ai/train_pozitif.py`, `ai/train_negatif.py` | Metin üretme modellerinin eğitimi |
| `ai/TFmodel.py`, `ai/prediction.py` | GRU modeli ve yorum üretimi |

## Çalıştırma

Python 3.10 ile hazırlandı.

1. Kütüphaneleri ve Türkçe kelime listesini kurun:

   ```bash
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('stopwords')"
   ```

2. `Index`, `Yorum` ve `Duygu` (1 olumlu, 0 olumsuz) sütunları olan veri setini ana klasöre `dataset.csv` adıyla koyun. Veri seti depoda yer almaz.
3. Komutları ana klasörden çalıştırın:

   ```bash
   python ai/text_mining.py
   python ai/sentiment_analysis.py
   python ai/sentiment_ltsm.py
   ```

Yorum üretmek için önce `train_pozitif.py` ve `train_negatif.py`, sonra `prediction.py` çalıştırılmalıdır. Eğitilmiş modeller boyutları nedeniyle depoda yer almaz.
