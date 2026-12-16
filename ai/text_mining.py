# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from wordcloud import WordCloud

from preprocessing import optimizasyon


##################################################
# VERI SETINI OKU
##################################################

dataset = pd.read_csv("dataset.csv")

# Ön işleme uygula
dataset = optimizasyon(dataset)


##################################################
# VERILERI AYIR
##################################################

pozitif_yorumlar = dataset[
    dataset["Duygu"] == 1
]["Yorum"].astype(str)

negatif_yorumlar = dataset[
    dataset["Duygu"] == 0
]["Yorum"].astype(str)


##################################################
# ANALIZ FONKSIYONU
##################################################

def analiz_yap(yorumlar, baslik):

    print("\n")
    print("="*60)
    print(baslik)
    print("="*60)


    ##################################################
    # BAG OF WORDS
    ##################################################

    print("\nBAG OF WORDS ANALIZI\n")

    vectorizer = CountVectorizer()

    X = vectorizer.fit_transform(yorumlar)

    kelimeler = vectorizer.get_feature_names_out()

    frekanslar = X.sum(axis=0).A1

    kelime_frekans = list(zip(kelimeler, frekanslar))

    kelime_frekans = sorted(
        kelime_frekans,
        key=lambda x: x[1],
        reverse=True
    )

    print("En sık kullanılan 20 kelime:\n")

    for kelime, frekans in kelime_frekans[:20]:
        print(kelime, ":", frekans)


    ##################################################
    # TF-IDF
    ##################################################

    print("\n")
    print("-"*50)
    print("TF-IDF ANALIZI")
    print("-"*50)

    tfidf = TfidfVectorizer()

    X_tfidf = tfidf.fit_transform(yorumlar)

    tfidf_kelimeler = tfidf.get_feature_names_out()

    ortalama_skor = X_tfidf.mean(axis=0).A1

    tfidf_skorlari = list(
        zip(tfidf_kelimeler, ortalama_skor)
    )

    tfidf_skorlari = sorted(
        tfidf_skorlari,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nEn önemli 20 kelime:\n")

    for kelime, skor in tfidf_skorlari[:20]:
        print(kelime, ":", round(skor, 4))


    ##################################################
    # BIGRAM ANALIZI
    ##################################################

    print("\n")
    print("-"*50)
    print("BIGRAM ANALIZI")
    print("-"*50)

    bigram_vectorizer = CountVectorizer(
        ngram_range=(2,2),
        max_features=5000
    )

    X_bigram = bigram_vectorizer.fit_transform(
        yorumlar
    )

    bigramlar = bigram_vectorizer.get_feature_names_out()

    bigram_frekans = X_bigram.sum(axis=0).A1

    bigram_sonuc = list(
        zip(bigramlar, bigram_frekans)
    )

    bigram_sonuc = sorted(
        bigram_sonuc,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nEn sık kullanılan 20 bigram:\n")

    for ifade, frekans in bigram_sonuc[:20]:
        print(ifade, ":", frekans)


    ##################################################
    # WORD CLOUD
    ##################################################

    print("\n")
    print("-"*50)
    print("WORD CLOUD")
    print("-"*50)

    tum_metin = " ".join(yorumlar)

    wordcloud = WordCloud(
        width=1200,
        height=600,
        background_color='white'
    ).generate(tum_metin)

    plt.figure(figsize=(15,8))

    plt.imshow(wordcloud)

    plt.axis("off")

    plt.title(baslik)

    plt.show()


    ##################################################
    # KELIME FREKANS GRAFIGI
    ##################################################

    top20 = kelime_frekans[:20]

    kelimeler_grafik = [x[0] for x in top20]

    frekanslar_grafik = [x[1] for x in top20]

    plt.figure(figsize=(12,6))

    plt.bar(
        kelimeler_grafik,
        frekanslar_grafik
    )

    plt.xticks(rotation=45)

    plt.title(
        baslik + " - Kelime Frekansları"
    )

    plt.xlabel("Kelimeler")

    plt.ylabel("Frekans")

    plt.tight_layout()

    plt.show()



##################################################
# POZITIF ANALIZ
##################################################

analiz_yap(
    pozitif_yorumlar,
    "POZITIF YORUM ANALIZI"
)


##################################################
# NEGATIF ANALIZ
##################################################

analiz_yap(
    negatif_yorumlar,
    "NEGATIF YORUM ANALIZI"
)