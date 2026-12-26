# NOTLAR — Ne denedim, ne yanlış gitti, nasıl düzelttim

## 1. Model seçimi: Logistic Regression mı, Random Forest mı?
İlk olarak Logistic Regression ile Random Forest arasında kararsız kaldım. Logistic Regression daha sade bir model, ama parametresi (`C`) değiştirildiğinde sonucun nasıl değişeceğini önceden tahmin etmek zor. Random Forest'ı seçtim, çünkü güven skorunun nereden geldiği (ağaçların tahminlerinin ortalaması) daha kolay açıklanıyor ve `n_estimators`, `max_depth` gibi parametrelerin etkisi sezgisel olarak yorumlanabiliyor.

## 2. Tahmin fonksiyonunun çıktısındaki tür isimleri
Kodun ilk sürümünde `tahmin_et` fonksiyonu tür isimlerini `np.str_('setosa')` gibi NumPy'a özel bir tipte döndürüyordu. Bu, ekrana yazdırıldığında karışık görünüyordu ve Gradio'nun beklediği düz metin değildi. İsimleri `str()` ile düz metne çevirerek sorunu düzelttim; artık sonuç `{'setosa': 1.0, ...}` şeklinde temiz görünüyor.

## 3. Parametre deneyi: beklentim tutmadı
`max_depth=1` yapınca her ağaç tek soru sorabileceği için doğruluğun belirgin şekilde düşeceğini bekliyordum. Deneyi çalıştırınca doğruluk düşmedi, hatta 0.900'den 0.967'ye çıktı; `n_estimators=1` (tek ağaç) ile de aynı şey oldu. İlk başta şaşırdım, sonra test setinde yalnızca 30 çiçek olduğunu, bir çiçeğin daha doğru bilinmesinin doğruluğu yaklaşık 3,3 puan değiştirdiğini fark ettim. Asıl fark güven skorlarındaydı: tek ağaçlı model sınırdaki çiçekte bile %100 emin görünüyordu, `max_depth=1` ise türleri ayırsa da %50 civarında kararsız kalıyordu. Bu deneyden, küçük bir test setinde sadece doğruluğa bakarak model seçmenin yanıltıcı olduğunu ve güven skorlarını da incelemek gerektiğini öğrendim. Sonuçlar `outputs/parametre_deneyi.csv` dosyasında.

## 4. Tanımadığı girdide aşırı özgüven
Listedeki 5. örnek girdi (5.5, 3.0, 3.0, 1.0) veri setinde pek görülmeyen ölçülere sahip olmasına rağmen model %100 eminlikle "versicolor" dedi. Bundan, modelin yalnızca bildiği 3 tür arasında seçim yapabildiğini ve güven skorunun "bu tahmin kesin doğru" anlamına gelmediğini öğrendim. Bu durumu README'de sınırlılık olarak belirttim.

## 5. Sunum için hazırlık
Gradio'nun paylaşım bağlantısının geçici olduğunu (en fazla 1 hafta) ve sınıfta internet sorunu yaşanabileceğini öğrendim. Bu yüzden arayüzün ekran görüntüsünü (`outputs/arayuz.png`) ve 15 saniyelik bir ekran kaydını yedek olarak hazırladım. Ayrıca sunumda hocanın seçeceği herhangi bir satırı açıklayabilmek için kodun her satırına Türkçe açıklama ekledim.
