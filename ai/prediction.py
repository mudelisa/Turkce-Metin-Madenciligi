# -*- coding: utf-8 -*-
import os
import re
import time
import nltk
import pickle
import pandas as pd
import numpy as np
import tensorflow as tf
from random import randint
from sklearn.feature_extraction.text import TfidfVectorizer

# Kendi yazdığın modüllerden importlar
from TFmodel import MyModel
from TFmodel import OneStep
from preprocessing import optimizasyon

# 1. VERI SETINI YÜKLE VE ÖN İŞLEMEDEN GEÇİR
print("Veri seti yükleniyor ve optimize ediliyor...")
dataset = pd.read_csv("dataset.csv")
dataset = optimizasyon(dataset)

# Pozitif ve Negatif yorumları ayır
pozitif_yorumlar = dataset[dataset["Duygu"] == 1]["Yorum"].astype(str)
negatif_yorumlar = dataset[dataset["Duygu"] == 0]["Yorum"].astype(str)


# 2. BAG OF WORDS / TF-IDF İLE AKILLI BAŞLANGIÇ KELİMESİ SEÇME FONKSİYONU
def bow_tf_idf_ile_kelime_sec(yorumlar, top_n=30):
    """
    Veri kümesindeki en önemli ve yüksek frekanslı kelimeleri analiz eder
    ve yapay zekanın eğitimi başlatması için içlerinden rastgele birini seçer.
    """
    if len(yorumlar) == 0:
        return "ürün"
        
    vectorizer = TfidfVectorizer(max_features=1000)
    X_tfidf = vectorizer.fit_transform(yorumlar)
    
    # Kelimeleri ve ortalama TF-IDF skorlarını al
    kelimeler = vectorizer.get_feature_names_out()
    ortalama_skorlar = X_tfidf.mean(axis=0).A1
    
    # En yüksek skora sahip kelimeleri sırala
    kelime_skorlari = list(zip(kelimeler, ortalama_skorlar))
    kelime_skorlari = sorted(kelime_skorlari, key=lambda x: x[1], reverse=True)
    
    # En önemli ilk N kelimeden birini rastgele seç (Örn: kargo, güzel, iade vb.)
    en_iyi_kelimeler = [k[0] for k in kelime_skorlari[:top_n]]
    
    # Kısa veya anlamsız tek harflileri ellemek için kontrol
    en_iyi_kelimeler = [k for k in en_iyi_kelimeler if len(k) > 2]
    
    return np.random.choice(en_iyi_kelimeler)


# 3. YAPAY ZEKA MODELLERİNİ YÜKLE
print("Eğitilmiş karakter bazlı modeller yükleniyor...")
try:
    model_negatif = tf.saved_model.load('ai/egitilmis_model_negatif')
    model_pozitif = tf.saved_model.load('ai/egitilmis_model_pozitif')
    print("Modeller başarıyla yüklendi!")
except Exception as e:
    print(f"Model yükleme hatası! Lütfen önce train_negatif.py ve train_pozitif.py dosyalarını çalıştırın. Hata: {e}")


# 4. GELİŞMİŞ YORUM ÜRETME FONKSİYONU
def akilli_yorum_uret(duygu, anahtar_kelime="-"):
    """
    Belirlenen duyguya göre akıllı başlangıç kelimesi seçer ve yorum üretir.
    """
    # Eğer kullanıcı spesifik bir kelime vermediyse (-), BoW/TF-IDF devreye girer
    if anahtar_kelime == "-":
        if duygu == 1:
            anahtar_kelime = bow_tf_idf_ile_kelime_sec(pozitif_yorumlar)
        else:
            anahtar_kelime = bow_tf_idf_ile_kelime_sec(negatif_yorumlar)
            
    print(f"-> Üretim Başlangıç Kelimesi ({'Pozitif' if duygu==1 else 'Negatif'}): '{anahtar_kelime}'")
    
    states = None
    next_char = tf.constant([anahtar_kelime])
    result = [next_char]

    # Karakter üretim döngüsü (100 karakter üretir)
    for _ in range(100):
        if duygu == 0:
            next_char, states = model_negatif.generate_one_step(next_char, states=states)
        else:
            next_char, states = model_pozitif.generate_one_step(next_char, states=states)

        result.append(next_char)

    return tf.strings.join(result)[0].numpy().decode("utf-8")


# ==============================================================================
# TEST ALANI
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("AKILLI METİN ÜRETİM TESTİ BAŞLIYOR")
    print("="*50)
    
    # 1. Test: BoW'dan gelen otomatik kelimeyle pozitif yorum üretme
    print("\n--- Test 1: Otomatik Pozitif Yorum ---")
    u_pozitif = akilli_yorum_uret(duygu=1, anahtar_kelime="-")
    print("Üretilen Sonuç:\n", u_pozitif)
    
    print("-" * 50)
    
    # 2. Test: BoW'dan gelen otomatik kelimeyle negatif yorum üretme
    print("\n--- Test 2: Otomatik Negatif Yorum ---")
    u_negatif = akilli_yorum_uret(duygu=0, anahtar_kelime="-")
    print("Üretilen Sonuç:\n", u_negatif)
    
    print("-" * 50)
    
    # 3. Test: Elimizle kelime vererek üretim yapma
    print("\n--- Test 3: Özel Kelimeyle Üretim ('kargo') ---")
    u_ozel = akilli_yorum_uret(duygu=1, anahtar_kelime="kargo")
    print("Üretilen Sonuç:\n", u_ozel)