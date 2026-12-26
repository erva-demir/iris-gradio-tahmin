# Iris Çiçeği Türü Tahmini — Random Forest + Gradio

**BGP 215 Bulut Bilişim ve Yapay Zekâ — Dönem Projesi 18: Gradio ile Model Arayüzü**

Google Colab'da eğitilen bir Random Forest modelini Gradio ile web arayüzüne dönüştüren proje. Kullanıcı bir çiçeğin 4 ölçüsünü girer; model çiçeğin türünü tahmin eder ve her tür için güven skorunu (olasılık çubuğu) gösterir.

![Arayüz ekran görüntüsü](outputs/arayuz.png)

---

## 1. Problem

Bir iris çiçeğinin çanak yaprak (sepal) ve taç yaprak (petal) ölçülerine bakarak üç türden hangisine ait olduğunu tahmin etmek: **setosa**, **versicolor** veya **virginica**. Amaç, eğitilen modeli kod bilmeyen birinin de kullanabileceği basit bir web arayüzüyle sunmak ve `share=True` ile herkese açık geçici bir bağlantı üzerinden paylaşmaktır.

## 2. Veri Kaynağı

| Bilgi | Açıklama |
|---|---|
| Veri seti | Iris veri seti (R. A. Fisher, 1936) |
| Boyut | 150 çiçek, 4 sayısal özellik, 3 tür (her türden 50 örnek) |
| Özellikler | Çanak yaprak uzunluğu, çanak yaprak genişliği, taç yaprak uzunluğu, taç yaprak genişliği (cm) |
| Erişim yolu | `sklearn.datasets.load_iris()` (scikit-learn ile birlikte gelir, indirme/hesap gerekmez) |
| Lisans | CC BY 4.0 (UCI Machine Learning Repository) |
| Kişisel veri | Yok — veri setinde gerçek kişi bilgisi bulunmaz |

**Kaynak bağlantıları (erişim tarihi: 23.12.2026):**
- UCI Machine Learning Repository — Iris: https://archive.ics.uci.edu/dataset/53/iris
- scikit-learn `load_iris` belgesi: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html
- scikit-learn `RandomForestClassifier` belgesi: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- Gradio belgeleri: https://www.gradio.app/docs

**Türkçe kaynaklar (erişim tarihi: 23.12.2026):**
- Google for Developers — Makine öğrenimi nedir? (sınıflandırma kavramı): https://developers.google.com/machine-learning/intro-to-ml/what-is-ml?hl=tr
- Google for Developers — Rastgele ormanlar (Random Forest): https://developers.google.com/machine-learning/decision-forests/random-forests?hl=tr
- Google for Developers — Sınıflandırma: Doğruluk, geri çağırma (recall), hassasiyet (precision) ve ilgili metrikler: https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall?hl=tr

## 3. Yöntem

1. Iris veri seti yüklenir.
2. Veri **%80 eğitim / %20 test** olarak bölünür (`random_state=42`, `stratify=y` ile her türden eşit sayıda test örneği).
3. **Random Forest** modeli (100 karar ağacı) eğitim verisiyle eğitilir.
4. Model, hiç görmediği 30 test çiçeğinde değerlendirilir: precision, recall, F1 ve karışıklık matrisi hesaplanıp `outputs/` klasörüne kaydedilir.
5. 5 farklı örnek girdi ile tahmin yapılır, sonuçlar tabloya kaydedilir.
6. **Parametre deneyi:** Model `n_estimators=1` ve `max_depth=1` ayarlarıyla yeniden eğitilir, doğruluk ve güven skorları varsayılan modelle karşılaştırılır.
7. **Gradio** ile 4 kaydırıcılı bir arayüz oluşturulur. Çıktı kutusu (`gr.Label`) her türün olasılığını çubuk olarak gösterir (bonus: olasılık çubuğu).
8. `launch(share=True)` ile herkese açık geçici bağlantı oluşturulur.

Kodda üç fonksiyon vardır:
- `modeli_egit(n_estimators, max_depth)` — veriyi böler, modeli eğitir, test tahminlerini döndürür.
- `tahmin_et(...)` — 4 ölçüyü alır, her tür için olasılığı (güven skoru) döndürür. Arayüz bu fonksiyonu çağırır.
- `parametre_deneyi()` — modeli farklı ayarlarla eğitip sonuçları karşılaştırır.

Akış şeması: `docs/` klasöründe.

## 4. Çalıştırma Adımları

### Google Colab ile (önerilen)
1. https://colab.research.google.com adresine gidin → **Not defteri yükle** → `iris_gradio.ipynb` dosyasını seçin.
2. **Çalışma zamanı → Tümünü çalıştır**.
3. 8. hücrenin altında `Running on public URL: https://....gradio.live` bağlantısı ve arayüz görünür.
4. 9. hücre `outputs/` klasörünü zip olarak indirir.

### Kendi bilgisayarınızda
```bash
pip install -r requirements.txt
python iris_gradio.py
```
Terminalde çıkan yerel ve herkese açık bağlantıdan arayüze ulaşabilirsiniz.

## 5. Sonuçlar

### Test verisi metrikleri (30 çiçek) — `outputs/metrik_tablosu.csv`

| Tür | Precision | Recall | F1-score | Örnek sayısı |
|---|---|---|---|---|
| setosa | 1.000 | 1.000 | 1.000 | 10 |
| versicolor | 0.818 | 0.900 | 0.857 | 10 |
| virginica | 0.889 | 0.800 | 0.842 | 10 |
| **Doğruluk (accuracy)** | | | **0.900** | 30 |
| Macro ortalama | 0.902 | 0.900 | 0.900 | 30 |

![Karışıklık matrisi](outputs/confusion_matrix.png)

### 5 farklı girdinin sonuç tablosu — `outputs/ornek_tahminler.csv`

| # | Çanak uz. | Çanak gen. | Taç uz. | Taç gen. | Açıklama | Tahmin | Güven skoru |
|---|---|---|---|---|---|---|---|
| 1 | 5.1 | 3.5 | 1.4 | 0.2 | Tipik setosa | setosa | 1.00 |
| 2 | 6.0 | 2.9 | 4.5 | 1.5 | Tipik versicolor | versicolor | 0.98 |
| 3 | 6.9 | 3.1 | 5.8 | 2.3 | Tipik virginica | virginica | 1.00 |
| 4 | 6.3 | 2.8 | 4.9 | 1.6 | İki tür arasında sınırda | versicolor | 0.60 |
| 5 | 5.5 | 3.0 | 3.0 | 1.0 | Alışılmadık ölçüler | versicolor | 1.00 |

**Yorum:** Model setosa türünü hatasız ayırıyor; hataların tamamı birbirine benzeyen versicolor ve virginica arasında. Sınırdaki 4. örnekte güven skorunun 0.60'a düşmesi, modelin kararsız kaldığı durumu doğru yansıtıyor. 5. örnekte ise veri setinde benzeri olmayan ölçülere rağmen modelin %100 emin görünmesi önemli bir sınırlılıktır (aşağıya bakınız).

### Parametre deneyi — `outputs/parametre_deneyi.csv`

| Ayar | Doğruluk | 5 örneğin ort. güveni | Sınırdaki örneğin güveni |
|---|---|---|---|
| Varsayılan (100 ağaç, derinlik sınırsız) | 0.900 | 0.916 | 0.600 |
| `n_estimators=1` (tek ağaç) | 0.967 | 1.000 | 1.000 |
| `max_depth=1` (her ağaç tek soru) | 0.967 | 0.586 | 0.505 |

**Yorum:** Tek ağaçlı model test verisinde daha yüksek doğruluk aldı, ama bu onun daha iyi olduğunu göstermez: test setinde yalnızca 30 çiçek var, 1 çiçeğin daha doğru bilinmesi doğruluğu yaklaşık 3,3 puan değiştiriyor. Asıl fark güven skorlarında: tek ağaç her tahmininde %100 emin görünüyor, sınırdaki çiçekte bile. Bunun sebebi, güven skorunun ağaçların ortalamasından gelmesi; tek ağaç olunca ortalama alınacak başka görüş kalmıyor. `max_depth=1` ise tersini yapıyor: ağaçlar yalnızca tek soru sorabildiği için model türleri ayırsa da emin olamıyor (güven ~%50). Bu deney, yalnızca doğruluğa bakarak model seçmenin yanıltıcı olabileceğini gösteriyor.

## 6. Sınırlılıklar

1. **Küçük veri seti:** Toplam 150 çiçek, test için yalnızca 30 örnek var. Tek bir test bölmesine dayalı sonuçlar, farklı bir bölmede birkaç puan değişebilir.
2. **Tanımadığı girdide aşırı özgüven:** Model yalnızca 3 türü bilir. Veri setinde benzeri olmayan ölçüler (5. örnek) ya da tamamen farklı bir çiçek girildiğinde bile bu 3 türden birini seçer ve yüksek güven skoru gösterebilir. Güven skoru, "bu tahmin kesin doğru" anlamına gelmez.
3. **Versicolor–virginica karışıklığı:** Bu iki türün ölçüleri birbirine yakın olduğu için hataların tamamı bu ikisi arasında oluşuyor.
4. **Geçici paylaşım bağlantısı:** `share=True` ile oluşan bağlantı geçicidir; Gradio'nun çıktısına göre en fazla 1 hafta açık kalır ve Colab oturumu kapandığında çalışmayı durdurur. Kalıcı yayın için ayrı bir barındırma gerekir.
5. **Colab bağımlılığı:** Arayüz, Colab oturumu açık ve internet bağlantısı varken çalışır. Bu yüzden yedek olarak ekran görüntüsü ve ekran kaydı hazırlanmıştır.

## 7. Depo Yapısı

```
iris-gradio-tahmin/
├── iris_gradio.ipynb      # Colab not defteri (asıl çalışma)
├── iris_gradio.py         # aynı kodun .py hâli
├── requirements.txt       # gerekli kütüphaneler
├── README.md              # bu dosya
├── NOTLAR.md              # ne denedim, ne yanlış gitti, nasıl düzelttim
├── docs/                  # akış şeması
└── outputs/               # kodun ürettiği çıktı dosyaları
    ├── metrik_tablosu.csv
    ├── confusion_matrix.png
    ├── ornek_tahminler.csv
    ├── parametre_deneyi.csv
    └── arayuz.png
```

## 8. Kullanılan Araçlar

Python, scikit-learn, pandas, matplotlib, Gradio, Google Colab. Sanal makine, Docker veya ücretli hizmet kullanılmamıştır; API anahtarı gerekmez.
