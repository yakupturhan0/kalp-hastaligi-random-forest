# Kalp Hastalığı Sınıflandırması — Rassal Orman Sınıflandırma (Random Forest Classification)

**Öğrenci:** Yakup Turhan · **Kategori:** Sınıflandırma · **Algoritma:** Rassal Orman Sınıflandırma

🌐 **Canlı uygulama:** https://kalp-hastaligi-siniflandirma.streamlit.app

Bu projede hastaların klinik verilerinden **kalp hastası** veya **sağlıklı** olarak sınıflandıran bir
**Rassal Orman Sınıflandırma (Random Forest Classification)** modeli geliştirilmektedir.
Proje 4 hafta sürecek ve ilerleme her hafta bu README'de güncellenecektir.

> ⚠️ Bu proje eğitim amaçlıdır. Model bir **teşhis aracı değildir**, tıbbi karar için kullanılamaz.

---

## 🎯 Amaç

- Kalp hastalığı riskini etkileyen faktörleri veri analiziyle ortaya çıkarmak
- Rassal Orman modelini eğitmek ve tek bir Karar Ağacı / Lojistik Regresyon ile karşılaştırmak
- Sağlık alanına uygun metriklerle (özellikle **recall**) modeli değerlendirmek
- Sonucu basit bir **Streamlit** arayüzü ile kullanılabilir hale getirmek

## 🌲 Rassal Orman Nedir?

Rassal Orman, çok sayıda karar ağacının birlikte karar verdiği bir topluluk (ensemble) yöntemidir:

1. **Bootstrap (Bagging):** Her ağaç, veri setinden rastgele (tekrarlı) seçilmiş farklı bir örnekle eğitilir.
2. **Rastgele özellik seçimi:** Her bölünmede tüm sütunlar yerine rastgele bir alt küme denenir.
3. **Çoğunluk oyu:** Sınıflandırmada sonucu ağaçların çoğunluğunun verdiği karar belirler.

Böylece tek bir ağacın ezberleme (overfitting) eğilimi azalır, model daha kararlı hale gelir.

**Neden ölçeklendirme (scaling) gerekmez?** Karar ağaçları bir sütunu "değer < eşik" sorusuyla böler;
sadece değerlerin **sıralaması** önemlidir, büyüklüğü değil. Bu yüzden Rassal Orman'da ölçeklendirme yapılmaz.
Ölçeklendirme yalnızca karşılaştırma için kullanılan Lojistik Regresyon modelinde uygulanmıştır.

## 📊 Veri Seti

**Heart Failure Prediction Dataset** — Kaggle (fedesoriano)
🔗 https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

- 918 hasta, 11 özellik + 1 hedef değişken
- Dosya `data/raw/heart.csv` konumuna konulmalıdır

| Sütun | Açıklama |
|---|---|
| `Age` | Yaş |
| `Sex` | Cinsiyet (M / F) |
| `ChestPainType` | Göğüs ağrısı tipi (TA, ATA, NAP, ASY) |
| `RestingBP` | Dinlenme kan basıncı (mm Hg) |
| `Cholesterol` | Serum kolesterol (mg/dl) |
| `FastingBS` | Açlık kan şekeri > 120 mg/dl (1 / 0) |
| `RestingECG` | Dinlenme EKG sonucu (Normal, ST, LVH) |
| `MaxHR` | Ulaşılan maksimum kalp atış hızı |
| `ExerciseAngina` | Egzersizle oluşan anjina (Y / N) |
| `Oldpeak` | ST depresyonu |
| `ST_Slope` | ST segment eğimi (Up, Flat, Down) |
| **`HeartDisease`** | **Hedef:** 1 = kalp hastalığı var, 0 = yok |

## 📁 Proje Yapısı

```
kalp-hastaligi-random-forest/
├── data/
│   ├── raw/              # Ham veri (heart.csv) — değiştirilmez
│   └── processed/        # Temizlenmiş veri
├── notebooks/
│   ├── 01_eda.ipynb             # Keşifsel veri analizi
│   └── 02_model.ipynb           # Sınıflandırma modeli ve test değerlendirmesi
├── src/
│   ├── preprocess.py     # Veri temizleme ve dönüştürme
│   ├── train.py          # Model eğitimi
│   └── evaluate.py       # Metrikler ve grafikler
├── models/               # Kaydedilmiş model (.pkl)
├── reports/figures/      # Grafikler
├── app/app.py            # Streamlit arayüzü
├── docs/PLAN.md          # 4 haftalık iş planı
├── requirements.txt
└── README.md
```

## ⚙️ Kurulum

```bash
git clone https://github.com/yakupturhan0/kalp-hastaligi-random-forest.git
cd kalp-hastaligi-random-forest
python -m venv venv
# Windows: venv\Scripts\activate   |   Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## 🚀 Modeli Eğitme

`data/raw/heart.csv` yerindeyken proje ana klasöründe:

```bash
python src/train.py          # Lojistik Regresyon, Karar Ağacı ve Rassal Orman'ı eğitir
python src/train.py --tune   # + GridSearchCV ile Rassal Orman hiperparametre ayarı
```

Çıktılar:
- `reports/sonuclar.csv` → modellerin test sonuçları
- `reports/figures/` → karmaşıklık matrisi, ROC eğrileri, özellik önemi, ağaç sayısı–doğruluk grafiği
- `models/rassal_orman.pkl` → kaydedilmiş model


## 🖥️ Uygulama (Streamlit)

Eğitilmiş model, tarayıcıda açılan basit bir arayüzle kullanılabilir:

    streamlit run app/app.py

- Hasta bilgileri (yaş, tansiyon, kolesterol, göğüs ağrısı tipi vb.) elle girilebilir.
- **🎲 Rastgele hasta oluştur:** Gerçekçi aralıklarda rastgele değerler üretir.
- **📋 Veri setinden gerçek hasta seç:** Modelin eğitimde hiç görmediği test verisinden bir hasta seçer ve modelin atadığı sınıfı **gerçek sınıfla** karşılaştırır.
- Sonuç olarak kalp hastalığı olasılığı, risk durumu ve modelin en çok önem verdiği özellikler gösterilir.

Ayrıntılı görev listesi: [docs/PLAN.md](docs/PLAN.md)


## 📅 Haftalık İlerleme

| Hafta | Konu | Durum |
|---|---|---|
| 1 | Repo kurulumu, veri seti, keşifsel veri analizi (EDA) | ✅ Tamamlandı |
| 2 | Ön işleme, temel modeller, ilk Rassal Orman | ✅ Tamamlandı |
| 3 | Hiperparametre ayarı, değerlendirme, özellik önemi | ✅ Tamamlandı |
| 4 | Streamlit arayüzü, raporlama, sunum | ✅ Tamamlandı |

## 🔍 Veri Analizi Bulguları (EDA)

Ayrıntılar: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

- Veri seti **918 hasta** ve **12 sütundan** (6 sayısal, 5 kategorik, 1 hedef) oluşuyor. NaN değer ve tekrar eden satır yok.
- **Hatalı değerler:** `Cholesterol` sütununda **172**, `RestingBP` sütununda **1** satırda tıbben imkânsız 0 değeri var.
  Bu 0'ların **152'si hasta grubunda**; bu yüzden ham veride hastaların kolesterol ortalaması yanıltıcı biçimde düşük görünüyor.
  0 değerleri eksik kabul edilip eğitim verisinin medyanı ile dolduruldu.
- **Sınıf dengesi:** 508 hasta (%55.3), 410 sağlıklı (%44.7) → veri dengeli.
- Hastalarda **maksimum kalp atış hızı daha düşük** (ort. 128 / 148) ve **Oldpeak daha yüksek** (ort. 1.27 / 0.41).
- Hastalık oranı; **asemptomatik göğüs ağrısı (ASY)** olanlarda **%79**, **egzersizle anjina** olanlarda **%85**,
  **ST_Slope = Flat** olanlarda **%83**, **ST_Slope = Up** olanlarda ise sadece **%20**.
- Hedefle en güçlü korelasyonlar: `ST_Slope_Up` (−0.62), `ST_Slope_Flat` (+0.55), `ExerciseAngina` (+0.49), `Oldpeak` (+0.40), `MaxHR` (−0.40).

![Korelasyon](reports/figures/eda_korelasyon.png)

## 🔒 Veri Sızıntısının (Data Leakage) Önlenmesi

- Veri, modellemeden önce **%80 eğitim / %20 test** olarak ayrıldı (`stratify` ile sınıf oranı korundu).
- Eksik değer doldurma (medyan), one-hot encoding ve ölçeklendirme adımları bir **scikit-learn Pipeline** içinde tanımlandı.
  Bu sayede bu adımlar **sadece eğitim verisinden öğrenilir**; test verisi modele hiçbir şekilde sızmaz.
- Model karşılaştırması eğitim verisinde **5 katlı çapraz doğrulama** ile yapıldı; test verisi yalnızca son değerlendirmede kullanıldı.

## 🧪 Sınıflandırma ve Test Değerlendirmesi

Ayrıntılar ve tüm çıktılar: [`notebooks/02_model.ipynb`](notebooks/02_model.ipynb)

**Problem tipi:** İkili sınıflandırma. Model her hastayı iki sınıftan birine atar: **1 = kalp hastası**, **0 = sağlıklı**.
Çıktı sürekli bir sayı değil bir **sınıf etiketi** olduğu için problem regresyon değil sınıflandırmadır.

**Değerlendirme yöntemi:**
1. Veri %80 eğitim (734 hasta) / %20 test (184 hasta) olarak ayrıldı (`stratify` ile).
2. Eğitim verisinde **5 katlı çapraz doğrulama** yapıldı: Accuracy 0.856 ± 0.030, ROC-AUC 0.928 ± 0.025 → model kararlı.
3. Model tüm eğitim verisiyle eğitildi ve **hiç görmediği test verisinde** değerlendirildi.

**Test verisi – sınıflandırma raporu (Rassal Orman):**

| Sınıf | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Sağlıklı (0) | 0.886 | 0.854 | 0.870 | 82 |
| Hasta (1) | 0.886 | 0.912 | 0.899 | 102 |
| **Accuracy** | | | **0.886** | 184 |

**Karmaşıklık matrisi yorumu:** 184 test hastasının 163'ü doğru sınıflandırıldı.
70 Doğru Negatif, 93 Doğru Pozitif, 12 Yanlış Pozitif (sağlıklıya "hasta"), **9 Yanlış Negatif** (hastaya "sağlıklı" — en tehlikeli hata).

**Aşırı öğrenme kontrolü:** Varsayılan Rassal Orman eğitimde %100, testte %88.6 başarı gösterdi.

### Hiperparametre ayarı (GridSearchCV)

36 parametre kombinasyonu eğitim verisinde 5 katlı çapraz doğrulama ile denendi (skor: ROC-AUC).
En iyi parametreler: `max_depth=5`, `max_features="sqrt"`, `min_samples_leaf=2`, `n_estimators=100`.

| Metrik (test) | Varsayılan RF | Ayarlı RF |
|---|---|---|
| Accuracy | 0.886 | 0.886 |
| Precision | 0.886 | 0.879 |
| **Recall** | 0.912 | **0.922** |
| F1-Score | 0.899 | 0.900 |
| ROC-AUC | 0.931 | 0.932 |
| Eğitim Accuracy | 1.000 | 0.895 |

Ağaç derinliği sınırlandığı için **eğitim–test farkı 11.4 puandan 1 puana indi** (ezber azaldı) ve
**kaçırılan hasta sayısı 9'dan 8'e düştü**. Doğruluk aynı kalırken model daha genellenebilir hale geldi.

![Test karmaşıklık matrisi](reports/figures/test_karmasiklik_matrisi.png)

## 📈 Sonuçlar

Test verisi (184 hasta) üzerindeki sonuçlar:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0.886 | 0.886 | 0.912 | 0.899 | 0.933 |
| Karar Ağacı | 0.777 | 0.802 | 0.794 | 0.798 | 0.775 |
| **Rassal Orman** | **0.886** | **0.886** | **0.912** | **0.899** | **0.931** |

### Karmaşıklık Matrisi (Rassal Orman)

| | Model: Sağlıklı | Model: Hasta |
|---|---|---|
| **Gerçek: Sağlıklı** | 70 | 12 |
| **Gerçek: Hasta** | 9 | 93 |

![Karmaşıklık matrisi](reports/figures/karmasiklik_matrisi_rassal_orman.png)

### Yorum

- **Rassal Orman, tek Karar Ağacından yaklaşık 11 puan daha başarılı** (doğruluk %88.6 / %77.7, ROC-AUC 0.93 / 0.78).
  Tek ağaç eğitim verisini ezberlerken, yüzlerce ağacın çoğunluk oyu bu hatayı dengeliyor.
- Sağlık alanında en kritik metrik **Recall**'dur: Model test verisindeki 102 hastanın **93'ünü (%91.2) doğru yakaladı**,
  9 hastayı kaçırdı. Hasta birine "sağlıklı" demek, sağlıklı birine "hasta" demekten daha tehlikeli bir hatadır.
- Lojistik Regresyon ile benzer sonuç alınması, bu veri setindeki ilişkilerin büyük ölçüde doğrusal olduğunu gösteriyor.
  Rassal Orman'ın avantajı; ölçeklendirme gerektirmemesi ve **özellik önemi** ile yorumlanabilir sonuç vermesi.
- **Ağaç sayısı etkisi:** Tek ağaçla %81.5 olan doğruluk, 25 ağaçtan sonra ~%88'de sabitleniyor.

![Ağaç sayısı](reports/figures/agac_sayisi_dogruluk.png)

### Özellik Önemi

Modelin en çok önem verdiği özellikler: **ST_Slope (Up/Flat), MaxHR, Oldpeak, ChestPainType_ASY**.
Bu sonuç EDA'daki korelasyon bulgularıyla uyumludur.

![Özellik önemi](reports/figures/ozellik_onemi.png)

## 🛠️ Kullanılan Teknolojiler

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit · Jupyter
