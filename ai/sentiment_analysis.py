# -*- coding: utf-8 -*-

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Kendi yazdığımız fonksiyonu ve güçlendirilmiş ek_veriler'i içeri aktarıyoruz
from preprocessing import optimizasyon, ek_veriler

##################################################
# VERI SETINI OKU VE GENİŞLET
##################################################

dataset = pd.read_csv("dataset.csv")

# ÇÖZÜM 1: Güçlendirilmiş kural paketini ana veri setine ekliyoruz
dataset = pd.concat([dataset, ek_veriler], ignore_index=True)

# Ön işleme uygula (Artık notkötü, notgüzel gibi birleşik kelimeler hazır)
dataset = optimizasyon(dataset)

##################################################
# X VE Y AYIR
##################################################

X = dataset["Yorum"].astype(str)
Y = dataset["Duygu"]

##################################################
# TF-IDF
##################################################

vectorizer = TfidfVectorizer(
    max_features=8000,
    max_df=0.85,
    min_df=2,
    ngram_range=(1,2)
)

X_tfidf = vectorizer.fit_transform(X)

##################################################
# TRAIN TEST SPLIT
##################################################

X_train, X_test, Y_train, Y_test = train_test_split(
    X_tfidf,
    Y,
    test_size=0.2,
    random_state=42
)

##################################################
# MODELLERİ OLUŞTUR VE EĞİT
##################################################

print("\nModeller eğitiliyor...\n")


# class_weight="balanced" parametresini ekliyoruz
model_lr = LogisticRegression(class_weight="balanced")
model_nb = MultinomialNB()

model_lr.fit(X_train, Y_train)
model_nb.fit(X_train, Y_train)

##################################################
# TAHMIN
##################################################

pred_lr = model_lr.predict(X_test)
pred_nb = model_nb.predict(X_test)

##################################################
# SONUCLAR (Her iki model için ayrı ayrı)
##################################################

print("="*50)
print("LOGISTIC REGRESSION SONUCLARI")
print("="*50)
print(f"Accuracy: {accuracy_score(Y_test, pred_lr) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(Y_test, pred_lr))
print("\nConfusion Matrix:\n", confusion_matrix(Y_test, pred_lr))

print("\n" + "="*50)
print("NAIVE BAYES SONUCLARI")
print("="*50)
print(f"Accuracy: {accuracy_score(Y_test, pred_nb) * 100:.2f}%")
print("\nClassification Report:\n", classification_report(Y_test, pred_nb))
print("\nConfusion Matrix:\n", confusion_matrix(Y_test, pred_nb))

##################################################
# VEKTÖRLEŞTİRİCİ VE MODELLERİ KAYDETMA (İleride kullanmak için)
##################################################
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("model_lr.pkl", "wb") as f:
    pickle.dump(model_lr, f)
with open("model_nb.pkl", "wb") as f:
    pickle.dump(model_nb, f)

##################################################
# CANLI TEST DÖNGÜSÜ (Nötr Destekli & Karşılaştırmalı)
##################################################

print("\n" + "#"*50)
print("CANLI TEST BAŞLADI (Çıkmak için Ctrl+C yapabilirsiniz)")
print("#"*50)

while True:
    yorum = input("\nYorum girin : ")
    
    # Gelen metni optimize ediyoruz
    geci_df = pd.DataFrame({"Yorum": [yorum]})
    geci_df = optimizasyon(geci_df)
    temiz_metin = geci_df.iloc[0]["Yorum"]
    
    # TF-IDF dönüşümü
    yorum_vector = vectorizer.transform([temiz_metin])
    
    # predict() yerine predict_proba() kullanarak [Negatif_Olasılığı, Pozitif_Olasılığı] matrisini alıyoruz
    # [0][1] diyerek doğrudan POZİTİF olma olasılık skorunu çekiyoruz (0.0 ile 1.0 arasında bir değer gelir)
    skor_lr = model_lr.predict_proba(yorum_vector)[0][1]
    skor_nb = model_nb.predict_proba(yorum_vector)[0][1]
    
    # Ekrana basarken işlenen halini ve skorları görelim
    print(f"İşlenen Metin: '{temiz_metin}'")
    print("-" * 45)
    
    # LOGISTIC REGRESSION İÇİN EŞİK KONTROLÜ
    if skor_lr > 0.60:
        sonuc_lr = "POZITIF YORUM"
    elif skor_lr < 0.40:
        sonuc_lr = "NEGATIF YORUM"
    else:
        sonuc_lr = "NÖTR YORUM"
        
    # NAIVE BAYES İÇİN EŞİK KONTROLÜ
    if skor_nb > 0.60:
        sonuc_nb = "POZITIF YORUM"
    elif skor_nb < 0.40:
        sonuc_nb = "NEGATIF YORUM"
    else:
        sonuc_nb = "NÖTR YORUM"

    print(f"Logistic Regression (Skor: {skor_lr:.4f}) -> {sonuc_lr}")
    print(f"Naive Bayes         (Skor: {skor_nb:.4f}) -> {sonuc_nb}")
    print("-" * 45)