# 4 Haftalık İş Planı

Tamamlanan maddeler işaretlenmiştir (`[x]`).

---

## Hafta 1 — Kurulum ve Keşifsel Veri Analizi (EDA)

- [x] GitHub reposunun oluşturulması ve klasör yapısı
- [x] README, `.gitignore`, `requirements.txt`
- [x] Sanal ortam (venv) kurulumu ve paketlerin yüklenmesi
- [x] Veri setinin Kaggle'dan indirilip `data/raw/heart.csv` olarak eklenmesi
- [x] `notebooks/01_eda.ipynb`:
  - [x] Verinin boyutu, sütun tipleri, ilk satırlar (`shape`, `info`, `head`)
  - [x] Eksik değer ve tekrar eden satır kontrolü
  - [x] Hedef değişkenin dağılımı (sınıf dengesi)
  - [x] Sayısal değişkenlerin histogramları ve kutu grafikleri (aykırı değerler)
  - [x] Kategorik değişkenlerin hastalık durumuna göre dağılımı
  - [x] Korelasyon ısı haritası
  - [x] Hatalı değerlerin tespiti (`Cholesterol = 0`, `RestingBP = 0`)
- [x] Grafiklerin `reports/figures/` klasörüne kaydedilmesi
- [x] EDA bulgularının README'ye özet olarak eklenmesi

## Hafta 2 — Ön İşleme ve İlk Modeller

- [x] Hatalı / sıfır değerlerin ele alınması (eğitim verisinin medyanı ile doldurma)
- [x] Kategorik değişkenlerin one-hot encoding ile dönüştürülmesi
- [x] Eğitim / test ayrımı (%80 / %20, `stratify` ile)
- [x] `src/preprocess.py` dosyasının yazılması
- [x] Temel modeller: Lojistik Regresyon ve tek Karar Ağacı (`src/train.py`)
- [x] İlk Rassal Orman modeli (`src/train.py`)
- [x] Gerçek veriyle eğitimin çalıştırılması ve sonuçların README'ye işlenmesi

## Hafta 3 — İyileştirme ve Değerlendirme

- [x] `GridSearchCV` + 5 katlı çapraz doğrulama ile hiperparametre ayarı (`python src/train.py --tune`)
- [x] Metrikler: accuracy, precision, **recall**, F1, ROC-AUC
- [x] Karmaşıklık matrisi ve ROC eğrisi
- [x] Özellik önem (feature importance) grafiği
- [x] Ağaç sayısı – doğruluk ilişkisi grafiği
- [x] Modelin `models/` klasörüne kaydedilmesi (`joblib`)
- [x] README'deki sonuç tablosunun doldurulması
- [x] Ayar öncesi / sonrası karşılaştırmanın README'ye eklenmesi

- [x] `notebooks/02_model.ipynb`: sınıflandırma raporu, karmaşıklık matrisi, ROC ve test değerlendirmesi

## Hafta 4 — Uygulama ve Teslim

- [x] `app/app.py`: Streamlit ile sınıflandırma arayüzü (elle giriş, rastgele hasta, gerçek hasta testi)
- [x] README'nin güncellenmesi (sonuçlar, grafikler, uygulama)
- [x] Kod içi açıklama (yorum) satırları
- [ ] Sunum hazırlığı