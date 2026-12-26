"""
Iris Çiçeği Türü Tahmini — Random Forest + Gradio
BGP 215 Bulut Bilişim ve Yapay Zekâ — Proje 18
Çalıştırma:  pip install -r requirements.txt  &&  python iris_gradio.py
(Colab not defterinin .py hâli; LMS'e yüklenecek dosya.)
"""

import os                                   # işletim sistemi işlemleri: burada klasör oluşturmak için kullanıyoruz
import pandas as pd                         # tablo (DataFrame) oluşturup CSV dosyasına kaydetmek için; "pd" kısa adıdır
import matplotlib.pyplot as plt             # grafik çizip PNG olarak kaydetmek için; "plt" kısa adıdır
from sklearn.datasets import load_iris      # scikit-learn'ün içinde hazır gelen Iris veri setini yükleyen fonksiyon
from sklearn.model_selection import train_test_split    # veriyi eğitim ve test diye ikiye bölen fonksiyon
from sklearn.ensemble import RandomForestClassifier     # kullanacağımız model: birçok karar ağacından oluşan "orman"
from sklearn.metrics import classification_report, ConfusionMatrixDisplay  # precision/recall/F1 raporu ve karışıklık matrisi çizimi
import gradio as gr                         # web arayüzü kütüphanesi; "gr" kısa adıdır

os.makedirs("outputs", exist_ok=True)       # "outputs" klasörünü oluşturur; exist_ok=True: klasör zaten varsa hata vermez

iris = load_iris()                          # veri setini yükler: 150 çiçek, her biri için 4 ölçü ve 1 tür bilgisi
X, y = iris.data, iris.target               # X: 4 ölçü (modelin girdisi), y: tür numarası 0/1/2 (modelin tahmin edeceği şey)
TUR_ISIMLERI = list(iris.target_names)      # tür numaralarının isimleri: 0=setosa, 1=versicolor, 2=virginica

def modeli_egit(n_estimators=100, max_depth=None):          # FONKSİYON 1: modeli eğitir; parantez içindekiler varsayılan ayarlar
    """Veriyi böler, Random Forest modelini eğitir ve test sonuçlarını döndürür."""   # fonksiyonun ne yaptığını anlatan açıklama (docstring)
    X_train, X_test, y_train, y_test = train_test_split(    # veriyi 4 parçaya böler: eğitim girdileri/test girdileri/eğitim cevapları/test cevapları
        X, y, test_size=0.2, random_state=42, stratify=y)   # %20 test (30 çiçek); random_state=42 hep aynı bölme; stratify=y her türden eşit sayıda
    model = RandomForestClassifier(                         # Random Forest modelini oluşturur (henüz eğitilmedi)
        n_estimators=n_estimators,                          # ormandaki karar ağacı sayısı (varsayılan 100)
        max_depth=max_depth,                                # her ağacın en fazla kaç seviye soru sorabileceği (None = sınırsız)
        random_state=42)                                    # ağaçların rastgeleliği sabit olsun, her çalıştırmada aynı sonuç çıksın
    model.fit(X_train, y_train)                             # modeli EĞİTİR: eğitim verisindeki ölçü-tür ilişkisini öğrenir
    y_pred = model.predict(X_test)                          # modelin hiç görmediği 30 test çiçeğinin türünü tahmin eder
    return model, y_test, y_pred                            # eğitilmiş modeli, gerçek test cevaplarını ve tahminleri geri verir

model, y_test, y_pred = modeli_egit()       # fonksiyonu varsayılan ayarlarla çalıştırır ve sonuçları 3 değişkene kaydeder

rapor = classification_report(              # her tür için precision, recall ve F1 değerlerini hesaplar
    y_test, y_pred,                         # gerçek cevaplar ile modelin tahminlerini karşılaştırır
    target_names=TUR_ISIMLERI,              # tabloda 0/1/2 yerine tür isimleri yazsın
    output_dict=True)                       # sonucu yazı yerine sözlük olarak versin ki tabloya çevirebilelim
metrik_tablosu = pd.DataFrame(rapor).transpose().round(3)   # sözlüğü tabloya çevirir, satır-sütunu yer değiştirir, 3 basamağa yuvarlar
metrik_tablosu.to_csv("outputs/metrik_tablosu.csv")         # tabloyu outputs klasörüne CSV dosyası olarak kaydeder
print(metrik_tablosu)                                       # tabloyu ekranda da gösterir

ConfusionMatrixDisplay.from_predictions(    # karışıklık matrisini çizer: hangi tür hangi türle karıştırıldı
    y_test, y_pred,                         # gerçek cevaplar ve tahminler
    display_labels=TUR_ISIMLERI,            # eksenlerde tür isimleri yazsın
    cmap="Blues")                           # renk paleti mavi tonları olsun (koyu = çok örnek)
plt.title("Karışıklık Matrisi (Test Verisi)")                               # grafiğe başlık ekler
plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches="tight")   # grafiği PNG kaydeder; dpi=çözünürlük, tight=kenar boşluğunu kırpar
plt.show()                                                                  # grafiği ekranda gösterir

def tahmin_et(canak_uzunluk, canak_genislik, tac_uzunluk, tac_genislik):   # FONKSİYON 2: arayüzün çağırdığı fonksiyon, 4 ölçüyü alır
    """4 ölçüyü alır, her tür için olasılığı (güven skoru) sözlük olarak döndürür."""   # fonksiyonun açıklaması (docstring)
    girdi = [[canak_uzunluk, canak_genislik, tac_uzunluk, tac_genislik]]   # 4 ölçüyü çift köşeli parantezle listeye koyar: model "tablo" bekler
    olasiliklar = model.predict_proba(girdi)[0]     # her tür için olasılık hesaplar (toplamı 1); [0] tek satırımızı alır
    return {                                        # sözlük döndürür: {tür ismi: olasılık}
        str(TUR_ISIMLERI[i]): float(olasiliklar[i]) # her tür ismini düz yazıya, olasılığını ondalık sayıya çevirir
        for i in range(len(TUR_ISIMLERI))           # i = 0, 1, 2 için tekrarlar (3 tür)
    }                                               # Gradio'nun Label bileşeni bu sözlüğü olasılık çubukları olarak gösterir

ornek_girdiler = [                          # modeli denemek için 5 örnek çiçek (her biri: çanak uz., çanak gen., taç uz., taç gen.)
    [5.1, 3.5, 1.4, 0.2],                   # tipik setosa
    [6.0, 2.9, 4.5, 1.5],                   # tipik versicolor
    [6.9, 3.1, 5.8, 2.3],                   # tipik virginica
    [6.3, 2.8, 4.9, 1.6],                   # versicolor ile virginica arasında sınırda bir çiçek
    [5.5, 3.0, 3.0, 1.0],                   # veri setinde pek görülmeyen, alışılmadık ölçüler
]                                           # listenin sonu

satirlar = []                               # sonuç tablosunun satırlarını toplayacağımız boş liste
for g in ornek_girdiler:                    # 5 örneğin her biri için sırayla aşağıdaki işlemleri yap (g = o anki örnek)
    sonuc = tahmin_et(*g)                   # tahmin fonksiyonunu çağırır; *g listeyi 4 ayrı argüman olarak verir
    en_iyi = max(sonuc, key=sonuc.get)      # olasılığı en yüksek olan türü bulur (modelin tahmini)
    satirlar.append({                       # bu örnek için bir tablo satırı (sözlük) ekler
        "canak_uzunluk": g[0],              # 1. ölçü (listede 0. sırada)
        "canak_genislik": g[1],             # 2. ölçü
        "tac_uzunluk": g[2],                # 3. ölçü
        "tac_genislik": g[3],               # 4. ölçü
        "tahmin": en_iyi,                   # modelin tahmin ettiği tür
        "guven_skoru": round(sonuc[en_iyi], 3),   # o türün olasılığı = güven skoru, 3 basamağa yuvarlanmış
    })                                      # satırın sonu

sonuc_tablosu = pd.DataFrame(satirlar)      # satır listesini tabloya çevirir
sonuc_tablosu.to_csv("outputs/ornek_tahminler.csv", index=False)   # tabloyu CSV kaydeder; index=False: satır numaralarını yazma
print(sonuc_tablosu)                        # tabloyu ekranda da gösterir

from sklearn.metrics import accuracy_score  # doğruluk oranını (doğru tahmin / toplam) hesaplayan fonksiyon

def parametre_deneyi():                      # FONKSİYON 3: modeli farklı ayarlarla eğitip sonuçları karşılaştırır
    """Varsayılan, n_estimators=1 ve max_depth=1 ayarlarını karşılaştırır, tabloyu CSV'ye kaydeder."""   # fonksiyonun açıklaması
    ayarlar = {                              # denenecek ayarlar: {tabloda görünecek ad: modeli_egit'e verilecek ayar}
        "varsayılan (100 ağaç, derinlik sınırsız)": {},                   # boş sözlük = varsayılan ayarlar
        "n_estimators=1 (tek ağaç)": {"n_estimators": 1},                 # ormanda sadece 1 ağaç
        "max_depth=1 (her ağaç tek soru)": {"max_depth": 1},              # her ağaç sadece 1 soru sorabilir
    }                                        # sözlüğün sonu
    deney_satirlari = []                     # sonuç tablosunun satırlarını toplayacağımız boş liste
    for ad, ayar in ayarlar.items():         # her ayar için sırayla: ad = tablodaki isim, ayar = parametreler
        m, yt, yp = modeli_egit(**ayar)      # o ayarla yeni bir model eğitir; **ayar sözlüğü parametre olarak açar
        guvenler = m.predict_proba(ornek_girdiler).max(axis=1)   # 5 örnek için en yüksek olasılık (güven skoru)
        deney_satirlari.append({             # bu ayar için bir tablo satırı ekler
            "ayar": ad,                      # ayarın adı
            "dogruluk": round(accuracy_score(yt, yp), 3),          # 30 test çiçeğindeki doğruluk
            "ort_guven_5_ornek": round(guvenler.mean(), 3),       # 5 örnek girdinin ortalama güven skoru
            "sinirdaki_ornek_guven": round(guvenler[3], 3),       # 4. (sınırdaki) örneğin güven skoru
        })                                   # satırın sonu
    tablo = pd.DataFrame(deney_satirlari)    # satır listesini tabloya çevirir
    tablo.to_csv("outputs/parametre_deneyi.csv", index=False)     # tabloyu outputs klasörüne CSV olarak kaydeder
    return tablo                             # tabloyu geri verir

print(parametre_deneyi())                    # deneyi çalıştırır ve tabloyu ekranda gösterir

arayuz = gr.Interface(                      # Gradio arayüzünü oluşturur (girdi kutuları + fonksiyon + çıktı kutusu)
    fn=tahmin_et,                           # kullanıcı "Submit"e basınca çalışacak fonksiyon
    inputs=[                                # girdi bileşenleri: 4 kaydırıcı, sırası tahmin_et'in parametre sırasıyla aynı
        gr.Slider(4.0, 8.0, value=5.8, step=0.1, label="Çanak yaprak uzunluğu (cm)"),   # en az 4, en çok 8, başlangıç 5.8, 0.1'lik adım
        gr.Slider(2.0, 4.5, value=3.0, step=0.1, label="Çanak yaprak genişliği (cm)"),  # aralıklar Iris verisindeki min-max değerlere göre
        gr.Slider(1.0, 7.0, value=4.3, step=0.1, label="Taç yaprak uzunluğu (cm)"),     # label: kaydırıcının üstünde yazan başlık
        gr.Slider(0.1, 2.5, value=1.3, step=0.1, label="Taç yaprak genişliği (cm)"),    # value: sayfa açılınca kaydırıcının durduğu değer
    ],                                      # girdi listesinin sonu
    outputs=gr.Label(num_top_classes=3, label="Tahmin ve güven skoru"),  # çıktı: en olası türü ve 3 türün olasılık çubuklarını gösterir
    title="Iris Çiçeği Türü Tahmini",       # sayfanın en üstündeki başlık
    description="Çiçeğin 4 ölçüsünü girin; Random Forest modeli türünü ve güven skorunu göstersin.",  # başlığın altındaki açıklama
    examples=ornek_girdiler,                # arayüzün altında tıklanabilir hazır örnekler (yukarıdaki 5 çiçek)
)                                           # gr.Interface'in kapanış parantezi

if __name__ == "__main__":                  # bu dosya doğrudan çalıştırıldıysa (başka dosyadan çağrılmadıysa) aşağıyı çalıştır
    arayuz.launch(share=True)               # arayüzü başlatır; share=True: herkese açık geçici bir link (gradio.live) oluşturur
