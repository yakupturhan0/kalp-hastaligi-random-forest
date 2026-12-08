"""
Kalp Hastalığı Risk Sınıflandırması — Streamlit arayüzü

Çalıştırma (proje ana klasöründe):
    streamlit run app/app.py

Kullanıcı hasta bilgilerini girer (veya rastgele hasta oluşturur),
eğitilmiş Rassal Orman modeli hastayı 'kalp hastası' veya 'sağlıklı' sınıfına atar.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from preprocess import ZERO_AS_MISSING, clean_data, load_data, split_data  # noqa: E402

MODEL_PATH = ROOT / "models" / "rassal_orman.pkl"

# Ekranda Türkçe görünen seçenekler -> modelin beklediği değerler
SEX = {"Erkek": "M", "Kadın": "F"}
CHEST_PAIN = {
    "ASY – Asemptomatik (belirtisiz)": "ASY",
    "NAP – Anjina dışı göğüs ağrısı": "NAP",
    "ATA – Atipik anjina": "ATA",
    "TA – Tipik anjina": "TA",
}
RESTING_ECG = {
    "Normal": "Normal",
    "ST – ST-T dalga anormalliği": "ST",
    "LVH – Sol ventrikül hipertrofisi": "LVH",
}
YES_NO = {"Hayır": 0, "Evet": 1}
ANGINA = {"Hayır": "N", "Evet": "Y"}
ST_SLOPE = {"Up – Yukarı eğimli": "Up", "Flat – Düz": "Flat", "Down – Aşağı eğimli": "Down"}


def reverse(mapping, value):
    """Model değerinden ('M') ekrandaki etikete ('Erkek') döner."""
    return next(k for k, v in mapping.items() if v == value)


# ---------------------------------------------------------------------------
# Model ve veri
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    """Kaydedilmiş modeli yükler; yoksa kullanıcıyı uyarır."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_test_data():
    """Modelin eğitimde HİÇ görmediği test verisi (rastgele gerçek hasta seçmek için)."""
    df = clean_data(load_data())
    _, X_test, _, y_test = split_data(df)
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Form alanlarını dolduran yardımcılar (butonlara bağlı)
# ---------------------------------------------------------------------------
def set_form(p):
    """Bir hasta sözlüğündeki değerleri form alanlarına yazar."""
    st.session_state.age = int(p["Age"])
    st.session_state.sex = reverse(SEX, p["Sex"])
    st.session_state.cp = reverse(CHEST_PAIN, p["ChestPainType"])
    st.session_state.bp = int(p["RestingBP"])
    st.session_state.chol = int(p["Cholesterol"])
    st.session_state.fbs = reverse(YES_NO, int(p["FastingBS"]))
    st.session_state.ecg = reverse(RESTING_ECG, p["RestingECG"])
    st.session_state.maxhr = int(p["MaxHR"])
    st.session_state.angina = reverse(ANGINA, p["ExerciseAngina"])
    st.session_state.oldpeak = float(p["Oldpeak"])
    st.session_state.slope = reverse(ST_SLOPE, p["ST_Slope"])


def random_patient():
    """Gerçekçi aralıklarda tamamen rastgele (uydurma) bir hasta oluşturur."""
    rng = np.random.default_rng()
    set_form({
        "Age": rng.integers(30, 78),
        "Sex": rng.choice(["M", "F"], p=[0.7, 0.3]),
        "ChestPainType": rng.choice(["ASY", "NAP", "ATA", "TA"]),
        "RestingBP": rng.integers(95, 180),
        "Cholesterol": rng.integers(150, 350),
        "FastingBS": rng.choice([0, 1], p=[0.75, 0.25]),
        "RestingECG": rng.choice(["Normal", "ST", "LVH"]),
        "MaxHR": rng.integers(80, 195),
        "ExerciseAngina": rng.choice(["N", "Y"]),
        "Oldpeak": round(float(rng.uniform(0, 4)), 1),
        "ST_Slope": rng.choice(["Up", "Flat", "Down"], p=[0.45, 0.45, 0.1]),
    })
    st.session_state.true_label = None


def real_patient():
    """Test verisinden gerçek bir hasta seçer; gerçek sonucu da saklar."""
    X_test, y_test = get_test_data()
    i = np.random.default_rng().integers(len(X_test))
    p = X_test.iloc[i].copy()
    # Eksik (NaN) değerleri formda gösterebilmek için 0 yaz (modelde yine eksik sayılır)
    for col in ZERO_AS_MISSING:
        if pd.isna(p[col]):
            p[col] = 0
    set_form(p)
    st.session_state.true_label = int(y_test.iloc[i])


# ---------------------------------------------------------------------------
# Sayfa
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Kalp Hastalığı Risk Sınıflandırması", page_icon="🫀", layout="wide")

# Varsayılan form değerleri (ilk açılışta)
if "age" not in st.session_state:
    set_form({
        "Age": 54, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 130,
        "Cholesterol": 230, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 140,
        "ExerciseAngina": "N", "Oldpeak": 1.0, "ST_Slope": "Flat",
    })
    st.session_state.true_label = None

st.title("🫀 Kalp Hastalığı Risk Sınıflandırması")
st.caption("Rassal Orman Sınıflandırma (Random Forest Classification) · Heart Failure Prediction veri seti")
st.warning("Bu uygulama eğitim amaçlıdır, **tıbbi teşhis aracı değildir**.", icon="⚠️")

model = get_model()
if model is None:
    st.error("Model bulunamadı. Önce terminalde `python src/train.py` komutunu çalıştırın.")
    st.stop()

# --- Hızlı doldurma butonları ---
b1, b2, _ = st.columns([1, 1, 2])
b1.button("🎲 Rastgele hasta oluştur", on_click=random_patient,
          help="Gerçekçi aralıklarda uydurma değerler üretir")
b2.button("📋 Veri setinden gerçek hasta seç", on_click=real_patient,
          help="Modelin eğitimde görmediği test verisinden bir hasta seçer; gerçek sonucu da gösterir")

# --- Form ---
st.subheader("Hasta bilgileri")
c1, c2, c3 = st.columns(3)
with c1:
    st.number_input("Yaş", 18, 100, key="age")
    st.selectbox("Cinsiyet", list(SEX), key="sex")
    st.selectbox("Göğüs ağrısı tipi", list(CHEST_PAIN), key="cp")
    st.selectbox("Açlık kan şekeri > 120 mg/dl", list(YES_NO), key="fbs")
with c2:
    st.number_input("Dinlenme kan basıncı (mm Hg)", 0, 250, key="bp",
                    help="0 girilirse 'ölçülmedi' kabul edilir")
    st.number_input("Kolesterol (mg/dl)", 0, 650, key="chol",
                    help="0 girilirse 'ölçülmedi' kabul edilir")
    st.selectbox("Dinlenme EKG sonucu", list(RESTING_ECG), key="ecg")
with c3:
    st.number_input("Maksimum kalp atış hızı", 50, 220, key="maxhr")
    st.selectbox("Egzersizle oluşan anjina (göğüs ağrısı)", list(ANGINA), key="angina")
    st.number_input("Oldpeak (ST depresyonu)", -3.0, 7.0, step=0.1, format="%.1f", key="oldpeak")
    st.selectbox("ST segment eğimi", list(ST_SLOPE), key="slope")

# Formdaki değerleri modelin beklediği tabloya çevir
patient = pd.DataFrame([{
    "Age": st.session_state.age,
    "Sex": SEX[st.session_state.sex],
    "ChestPainType": CHEST_PAIN[st.session_state.cp],
    "RestingBP": st.session_state.bp,
    "Cholesterol": st.session_state.chol,
    "FastingBS": YES_NO[st.session_state.fbs],
    "RestingECG": RESTING_ECG[st.session_state.ecg],
    "MaxHR": st.session_state.maxhr,
    "ExerciseAngina": ANGINA[st.session_state.angina],
    "Oldpeak": st.session_state.oldpeak,
    "ST_Slope": ST_SLOPE[st.session_state.slope],
}])
for col in ZERO_AS_MISSING:  # eğitimdeki gibi: 0 -> eksik değer
    patient[col] = patient[col].replace(0, np.nan)

# --- Sınıflandırma ---
prob = float(model.predict_proba(patient)[0, 1])
pred = int(prob >= 0.5)

st.divider()
st.subheader("Sonuç")
r1, r2 = st.columns([1, 2])
with r1:
    if pred == 1:
        st.error(f"### 🔴 Kalp hastalığı riski YÜKSEK\nOlasılık: **%{100 * prob:.1f}**")
    else:
        st.success(f"### 🟢 Kalp hastalığı riski DÜŞÜK\nOlasılık: **%{100 * prob:.1f}**")
    st.markdown(f"**Atanan sınıf:** {'Hasta (1)' if pred == 1 else 'Sağlıklı (0)'}")
    st.progress(prob, text=f"Hastalık olasılığı: %{100 * prob:.1f}")

    true_label = st.session_state.get("true_label")
    if true_label is not None:
        gercek = "Hasta" if true_label == 1 else "Sağlıklı"
        if true_label == pred:
            st.info(f"✅ Bu hasta veri setinde gerçekten **{gercek}**. Model doğru sınıflandırdı.")
        else:
            st.info(f"❌ Bu hasta veri setinde aslında **{gercek}**. Model yanıldı.")

with r2:
    n_trees = len(model.named_steps["model"].estimators_)
    st.markdown(
        f"**Nasıl karar verildi?** Ormandaki **{n_trees} ağacın** her biri bu hasta için "
        "ayrı bir oy verdi. Ağaçların oylarının ortalaması "
        f"**%{100 * prob:.0f}** *hasta* yönünde. Bu oran %50'nin üzerindeyse sonuç "
        "**yüksek risk** olarak gösterilir."
    )
    rf = model.named_steps["model"]
    names = [n.split("__", 1)[1] for n in model.named_steps["preprocess"].get_feature_names_out()]
    importance = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False).head(8)
    st.markdown("**Modelin en çok önem verdiği özellikler**")
    st.bar_chart(importance, horizontal=True)
    # Not: horizontal parametresi Streamlit 1.36+ gerektirir.
