"""
Iris Çiçeği Türü Tahmini — Random Forest + Gradio
BTO 221 Bulut Bilişim ve Yapay Zekâ — Proje 18

Çalıştırma:  pip install -r requirements.txt  &&  python iris_gradio.py
(Colab not defterinin .py hâli; LMS'e yüklenecek dosya.)
"""

import os                                   # klasör oluşturmak için
import pandas as pd                         # tablo (DataFrame) oluşturup CSV'ye kaydetmek için
import matplotlib.pyplot as plt             # grafik çizip PNG olarak kaydetmek için
from sklearn.datasets import load_iris      # hazır Iris veri seti
from sklearn.model_selection import train_test_split    # veriyi eğitim/test diye bölmek için
from sklearn.ensemble import RandomForestClassifier     # kullanacağımız model
from sklearn.metrics import classification_report, ConfusionMatrixDisplay  # metrikler ve karışıklık matrisi
import gradio as gr                         # web arayüzü kütüphanesi

os.makedirs("outputs", exist_ok=True)       # çıktı dosyaları için outputs/ klasörü (varsa hata vermez)

iris = load_iris()                          # veri setini yükle: 150 çiçek, 4 ölçü, 3 tür
X, y = iris.data, iris.target               # X: ölçüler (girdiler), y: türler (0, 1, 2)
TUR_ISIMLERI = list(iris.target_names)      # ['setosa', 'versicolor', 'virginica']


def modeli_egit(n_estimators=100, max_depth=None):
    """Veriyi böler, Random Forest modelini eğitir ve test sonuçlarını döndürür."""
    # Verinin %80'i eğitim, %20'si test; random_state=42 her çalıştırmada aynı bölmeyi sağlar,
    # stratify=y her türden eşit oranda test örneği ayrılmasını sağlar
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    # n_estimators: ormandaki karar ağacı sayısı, max_depth: her ağacın en fazla derinliği
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)             # modeli eğitim verisiyle eğit
    y_pred = model.predict(X_test)          # modelin hiç görmediği test verisinde tahmin yap
    return model, y_test, y_pred

model, y_test, y_pred = modeli_egit()       # varsayılan ayarlarla modeli eğit


# Her tür için precision, recall, F1 hesapla (sadece accuracy yeterli değil — proje kuralı 5)
rapor = classification_report(y_test, y_pred, target_names=TUR_ISIMLERI, output_dict=True)
metrik_tablosu = pd.DataFrame(rapor).transpose().round(3)   # sözlüğü tabloya çevir, 3 basamağa yuvarla
metrik_tablosu.to_csv("outputs/metrik_tablosu.csv")         # tabloyu CSV olarak kaydet
print(metrik_tablosu)

# Karışıklık matrisi: hangi türü hangi türle karıştırdığını gösterir
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=TUR_ISIMLERI, cmap="Blues")
plt.title("Karışıklık Matrisi (Test Verisi)")
plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches="tight")  # PNG olarak kaydet
plt.show()


def tahmin_et(canak_uzunluk, canak_genislik, tac_uzunluk, tac_genislik):
    """4 ölçüyü alır, her tür için olasılığı (güven skoru) sözlük olarak döndürür."""
    girdi = [[canak_uzunluk, canak_genislik, tac_uzunluk, tac_genislik]]  # model 2 boyutlu liste bekler
    olasiliklar = model.predict_proba(girdi)[0]   # 3 türün olasılıkları, toplamı 1
    # Gradio'nun Label bileşeni {tür: olasılık} sözlüğünü olasılık çubukları olarak gösterir
    return {str(TUR_ISIMLERI[i]): float(olasiliklar[i]) for i in range(len(TUR_ISIMLERI))}


ornek_girdiler = [
    [5.1, 3.5, 1.4, 0.2],   # tipik setosa
    [6.0, 2.9, 4.5, 1.5],   # tipik versicolor
    [6.9, 3.1, 5.8, 2.3],   # tipik virginica
    [6.3, 2.8, 4.9, 1.6],   # versicolor ile virginica arasında sınırda bir çiçek
    [5.5, 3.0, 3.0, 1.0],   # veri setinde pek görülmeyen, alışılmadık ölçüler
]

satirlar = []
for g in ornek_girdiler:
    sonuc = tahmin_et(*g)                    # *g listeyi 4 ayrı argüman olarak verir
    en_iyi = max(sonuc, key=sonuc.get)       # olasılığı en yüksek tür
    satirlar.append({
        "canak_uzunluk": g[0], "canak_genislik": g[1],
        "tac_uzunluk": g[2], "tac_genislik": g[3],
        "tahmin": en_iyi,
        "guven_skoru": round(sonuc[en_iyi], 3),
    })

sonuc_tablosu = pd.DataFrame(satirlar)
sonuc_tablosu.to_csv("outputs/ornek_tahminler.csv", index=False)
print(sonuc_tablosu)


arayuz = gr.Interface(
    fn=tahmin_et,                            # kullanıcı "Submit"e basınca çağrılan fonksiyon
    inputs=[                                 # 4 kaydırıcı; aralıklar Iris verisindeki min-max değerlere göre
        gr.Slider(4.0, 8.0, value=5.8, step=0.1, label="Çanak yaprak uzunluğu (cm)"),
        gr.Slider(2.0, 4.5, value=3.0, step=0.1, label="Çanak yaprak genişliği (cm)"),
        gr.Slider(1.0, 7.0, value=4.3, step=0.1, label="Taç yaprak uzunluğu (cm)"),
        gr.Slider(0.1, 2.5, value=1.3, step=0.1, label="Taç yaprak genişliği (cm)"),
    ],
    outputs=gr.Label(num_top_classes=3, label="Tahmin ve güven skoru"),  # olasılık çubukları
    title="Iris Çiçeği Türü Tahmini",
    description="Çiçeğin 4 ölçüsünü girin; Random Forest modeli türünü ve güven skorunu göstersin.",
    examples=ornek_girdiler,                 # arayüzün altında tıklanabilir hazır örnekler
)


if __name__ == "__main__":
    arayuz.launch(share=True)                # share=True: herkese açık geçici bağlantı oluşturur
