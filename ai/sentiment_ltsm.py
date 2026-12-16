import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
import pickle

from preprocessing import optimizasyon, ek_veriler

dataset = pd.read_csv("dataset.csv")

# Verileri birleştiriyoruz
dataset = pd.concat([dataset, ek_veriler], ignore_index=True)
dataset = optimizasyon(dataset)

X = dataset["Yorum"].astype(str)
y = dataset["Duygu"]

# Tokenizer filtrelerinden alt tire riskini tamamen izole ettik
tokenizer = Tokenizer(oov_token="<OOV>") 
tokenizer.fit_on_texts(X)

toplam_kelime_sayisi = len(tokenizer.word_index) + 1
print(f"Veri setindeki toplam benzersiz kelime sayısı: {toplam_kelime_sayisi}")

X_seq = tokenizer.texts_to_sequences(X)
X_pad = pad_sequences(X_seq, maxlen=100, padding="post")

X_train, X_test, y_train, y_test = train_test_split(X_pad, y, test_size=0.2, random_state=42)

# Model mimarin gayet güzel, buraya dokunmuyoruz
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(toplam_kelime_sayisi, 256),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(128, return_sequences=True)),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Learning rate'i 0.0005'ten 0.001'e (varsayılan değer) çekelim ki daha kararlı adımlar atsın
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Patience (sabır) değerini 2'den 3'e çıkaralım, model biraz daha direnip tam öğrensin
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5, 
    restore_best_weights=True
)

model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test), callbacks=[early_stop])

def predict_sentiment(text):
    geci_df = pd.DataFrame({"Yorum": [text]})
    geci_df = optimizasyon(geci_df)
    temiz_metin = geci_df.iloc[0]["Yorum"]
    
    seq = tokenizer.texts_to_sequences([temiz_metin])
    pad = pad_sequences(seq, maxlen=100, padding="post")

    pred = model.predict(pad, verbose=0)[0][0]

    print(f"Girdi: '{text}' -> İşlenen: '{temiz_metin}' -> Skor: {pred:.4f}")

    if pred > 0.60:
        print("POZITIF")
    elif pred < 0.40:
        print("NEGATIF")
    else:
        print("NÖTR")
    print("-" * 30)

# Testlerimizi yeni kelime yapısına göre gözlemleyelim
predict_sentiment("bu ürün çok güzel")
predict_sentiment("bu ürün hiç güzel değil")
predict_sentiment("berbat bir deneyimdi")
predict_sentiment("bu ürün kötü değil")
predict_sentiment("bu ürün fena değil")
predict_sentiment("bu ürün iyi değil")

model.save("sentiment_model.keras")
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)