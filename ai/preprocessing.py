# -*- coding: utf-8 -*-
import re
import pandas as pd
from nltk.corpus import stopwords

ek_veriler_negatif = [
    {"Yorum": "hiç güzel değil", "Duygu": 0},
    {"Yorum": "iyi değil", "Duygu": 0},
    {"Yorum": "güzel değil", "Duygu": 0},
    {"Yorum": "harika değil", "Duygu": 0},
    {"Yorum": "ürün güzel değil", "Duygu": 0},
    {"Yorum": "bu ürün iyi değil", "Duygu": 0},
]

ek_veriler_pozitif = [
    {"Yorum": "kötü değil", "Duygu": 1},
    {"Yorum": "fena değil", "Duygu": 1},
    {"Yorum": "berbat değil", "Duygu": 1},
    {"Yorum": "hiç de kötü değil", "Duygu": 1},
    {"Yorum": "ürün kötü değil", "Duygu": 1},
    {"Yorum": "bu ürün fena değil", "Duygu": 1},
    # Modelin kafasına vurarak öğretmek için saf hallerini de ekliyoruz:
    {"Yorum": "notkötü", "Duygu": 1}, 
    {"Yorum": "notfena", "Duygu": 1}
]


# Her iki tarafı da eşit ve makul bir oranda çoğaltıyoruz
df_neg = pd.DataFrame(ek_veriler_negatif * 300)
df_poz = pd.DataFrame(ek_veriler_pozitif * 300) 

ek_veriler = pd.concat([df_neg, df_poz], ignore_index=True)

# İkisini birleştirip tek bir ek_veriler matrisi yapıyoruz
ek_veriler = pd.concat([df_neg, df_poz], ignore_index=True)

def optimizasyon(dataset):
    dataset = dataset.dropna().copy()
    stop_words = set(stopwords.words('turkish'))
    
    if "değil" in stop_words:
        stop_words.remove("değil")

    noktalamaIsaretleri = [
        '•', '!', '"', '#', '”', '“', '$', '%', '&',
        "'", '–', '(', ')', '*', '+', ',', '-', '.',
        '/', ':', ';', '<', '=', '>', '?', '@', '[',
        '\\', ']', '^', '_', '`', '{', '|', '}', '~',
        '0', '1', '2', '3', '4', '5', '6', '7', '8',
        '9', '…'
    ]

    for ind in dataset.index:
        body = str(dataset.at[ind, 'Yorum']).lower()
        body = re.sub(r'http\S+', '', body)

        for char in noktalamaIsaretleri:
            body = body.replace(char, " ")

        kelimeler = body.split()
        yeni_kelimeler = []
        
        i = 0
        while i < len(kelimeler):
            if i + 1 < len(kelimeler) and kelimeler[i+1] == "değil":
                if kelimeler[i] not in stop_words:
                    # DÜZELTME: Alt tireyi kaldırdık, kelimeleri birleştirdik!
                    yeni_kelimeler.append("not" + kelimeler[i]) 
                i += 2 
            else:
                if kelimeler[i] not in stop_words:
                    yeni_kelimeler.append(kelimeler[i])
                i += 1
                
        body = " ".join(yeni_kelimeler)
        dataset.at[ind, 'Yorum'] = body

    return dataset