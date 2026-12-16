import pickle
import pandas as pd
import tensorflow as tf
from keras.preprocessing.sequence import pad_sequences

# Optimizasyon fonksiyonunu dahil ediyoruz
from preprocessing import optimizasyon 

# modeli yükle
model = tf.keras.models.load_model("sentiment_model.keras")

# tokenizer yükle
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# tahmin fonksiyonu
def predict_sentiment(text):
    # ÇÖZÜM 2: Gelen metni tıpkı eğitimdeki gibi ön işlemden geçiriyoruz
    geci_df = pd.DataFrame({"Yorum": [text]})
    geci_df = optimizasyon(geci_df)
    temiz_metin = geci_df.iloc[0]["Yorum"]

    seq = tokenizer.texts_to_sequences([temiz_metin])

    pad = pad_sequences(
        seq,
        maxlen=100,
        padding="post"
    )

    pred = model.predict(pad, verbose=0)[0][0]
    
    # İşlenen metni de ekrana yazdıralım ki doğru çevrilmiş mi görelim
    print(f"\nGirdi: '{text}' -> İşlenen: '{temiz_metin}'")
    print(f"Skor: {pred:.4f}")

    if pred > 0.65:
        print("POZITIF YORUM")
    elif pred < 0.35:
        print("NEGATIF YORUM")
    else:
        print("NÖTR YORUM")
    print("-" * 30)

while True:
    yorum = input("Yorum girin : ")
    predict_sentiment(yorum)