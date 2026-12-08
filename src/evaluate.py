"""
Model değerlendirme: metrikler ve grafikler.
Grafikler reports/figures/ klasörüne kaydedilir.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Grafik penceresi açmadan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"


def compute_metrics(model, X_test, y_test):
    """
    Test verisi üzerinde metrikleri hesaplar.

    - Accuracy : Doğru sınıflandırılan örneklerin oranı
    - Precision: "Hasta" dediklerimizin ne kadarı gerçekten hasta?
    - Recall   : Gerçek hastaların ne kadarını yakalayabildik?  <- Sağlıkta en önemlisi
    - F1       : Precision ve Recall'un dengeli ortalaması
    - ROC-AUC  : Modelin hasta/sağlıklı ayırt etme gücü (1'e yakın = iyi)
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }


def plot_confusion_matrix(model, X_test, y_test, name="rassal_orman"):
    """Karmaşıklık matrisi: hangi sınıfta ne kadar hata yapıldığını gösterir."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=["Sağlıklı (0)", "Hasta (1)"],
        cmap="Blues", ax=ax,
    )
    ax.set_title("Karmaşıklık Matrisi")
    ax.set_xlabel("Modelin atadığı sınıf")
    ax.set_ylabel("Gerçek")
    fig.tight_layout()
    path = FIG_DIR / f"karmasiklik_matrisi_{name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_curves(models, X_test, y_test):
    """Tüm modellerin ROC eğrilerini tek grafikte karşılaştırır."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Rastgele sınıflandırıcı")
    ax.set_title("ROC Eğrileri")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = FIG_DIR / "roc_egrileri.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feature_importance(rf_pipeline, top_n=15):
    """
    Rassal Orman'ın hangi özelliklere ne kadar önem verdiğini gösterir.
    Pipeline içinden önce sütun isimlerini, sonra önem skorlarını alır.
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    preprocessor = rf_pipeline.named_steps["preprocess"]
    rf = rf_pipeline.named_steps["model"]

    names = preprocessor.get_feature_names_out()
    # "num__Age" -> "Age", "cat__ChestPainType_ASY" -> "ChestPainType_ASY"
    names = [n.split("__", 1)[1] for n in names]

    importances = pd.Series(rf.feature_importances_, index=names)
    importances = importances.sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(7, 6))
    importances.plot.barh(ax=ax, color="#2a9d8f")
    ax.set_title("Özellik Önem Dereceleri (Rassal Orman)")
    ax.set_xlabel("Önem skoru")
    fig.tight_layout()
    path = FIG_DIR / "ozellik_onemi.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, importances.sort_values(ascending=False)


def plot_trees_vs_accuracy(make_rf_pipeline, X_train, y_train, X_test, y_test):
    """
    Ağaç sayısı arttıkça test doğruluğunun nasıl değiştiğini gösterir.
    Rassal Orman'ın "çok ağaç = daha kararlı sonuç" mantığını görselleştirir.
    """
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tree_counts = [1, 5, 10, 25, 50, 100, 200, 300, 500]
    scores = []
    for n in tree_counts:
        pipe = make_rf_pipeline(n_estimators=n)
        pipe.fit(X_train, y_train)
        scores.append(accuracy_score(y_test, pipe.predict(X_test)))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tree_counts, scores, marker="o", color="#e76f51")
    ax.set_xscale("log")
    ax.set_xticks(tree_counts)
    ax.set_xticklabels(tree_counts)
    ax.set_xlabel("Ağaç sayısı (n_estimators)")
    ax.set_ylabel("Test doğruluğu")
    ax.set_title("Ağaç Sayısı - Doğruluk İlişkisi")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = FIG_DIR / "agac_sayisi_dogruluk.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, dict(zip(tree_counts, scores))
