# Windows'ta Kurulum ve Kullanım

Bu klasör, GitHub deposunun kopyasıdır. Depoda **kod bulunmadığı** için
(VISAPP 2023 makalesindeki mimariye göre) model, eğitim, değerlendirme ve
webcam demosu burada yeniden oluşturuldu.

## 1. Hazır ortam

| Bileşen | Konum / sürüm |
| --- | --- |
| Python | 3.12.10 — `C:\Users\m1er2\AppData\Local\Programs\Python\Python312\python.exe` |
| Sanal ortam | `C:\Users\m1er2\venvs\tsl-cnn` (OneDrive dışında, senkronize edilmez) |
| Paketler | TensorFlow, OpenCV, NumPy, Matplotlib, scikit-learn, PyYAML, Pillow, MediaPipe |

> Bilgisayardaki varsayılan `python` sürümü 3.15'tir ve TensorFlow'u
> desteklemez. Bu yüzden komutlarda **her zaman** sanal ortamın Python'unu
> kullanın:

```powershell
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe --version
```

Alternatif olarak PowerShell'de ortamı etkinleştirebilirsiniz:

```powershell
C:\Users\m1er2\venvs\tsl-cnn\Scripts\Activate.ps1
```

(Etkinleştirme betiği engellenirse yukarıdaki tam yolu kullanmak yeterlidir.)

## 2. Veri setini indirme (190 MB)

```powershell
cd "C:\Users\m1er2\OneDrive\Belgeler\Varsayılan Proje\Turkish-Sign-Language-Recognation-using-CNN-with-new-Alphabet-dataset"
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe utils\download_dataset.py --dest dataset
```

Betik Dropbox ZIP dosyasını indirir, açar, sınıf klasörlerini doğrular ve
özet yazdırır. Beklenen yapı:

```
dataset\
  TSL-DATASET\
    A\  *.png
    B\  *.png
    C\  ...
    Ç\  ...
    ...
    Z\  *.png
```

Toplam 22 sınıf (Ğ, İ, J, Ö, Ş, Ü, Y dinamik harfler olduğu için yoktur) ve
27.064 PNG görsel. Arşiv macOS'ta oluşturulduğu için `__MACOSX` ve
`.DS_Store` girdileri vardır; betik bunları atlar ve ASCII adlı `C_`
klasörünü otomatik olarak `Ç` yapar. ZIP'i saklamak isterseniz `--keep-zip`
ekleyin.

Veri setini başka bir yerden indirdiyseniz `--data-dir` ile klasörü
gösterebilirsiniz. Arşivde `train/test` ayırımı varsa eğitimde
`--data-dir dataset\train` kullanın.

## 3. Eğitim

```powershell
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\train.py
```

Varsayılanlar `training\config.yaml` dosyasından okunur (makale ayarları):

- 64×64 RGB giriş, 4 Conv (32/64/128/256, 3×3), 3 MaxPool, ReLU, 5 BatchNorm
- 5 tam bağlı katman (512→256→128→64→22), son katmandan önce BatchNorm
- KL divergence kaybı, Adam, öğrenme oranı 0.002, erken durdurma
- %20 doğrulama ayrımı, tohum 42

Komut satırından geçici değişiklikler:

```powershell
# 10 epoch, 64 batch, dropout 0.3
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\train.py --epochs 10 --batch-size 64 --dropout 0.3

# farklı veri klasörü
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\train.py --data-dir "D:\veri\TSL-DATASET"
```

Çıktılar:

| Dosya | Açıklama |
| --- | --- |
| `models\tsl_cnn.keras` | En iyi model |
| `models\model_info.json` | Sınıf adları, görüntü boyutu, metrikler |
| `results\training_curves.png` | Doğruluk/kayıp grafikleri |
| `results\training_log.csv` | Epoch bazında kayıt |
| `results\training_summary.json` | Eğitim özeti |

Bu makinede (i3-10110U, 3,8 GB RAM, GPU yok) 27 bin görselle bir epoch
yaklaşık 3–4,5 dakika sürer. `config.yaml` bu nedenle batch 64 ve 20 epoch
olarak ayarlıdır. Eğitimde erken durdurma kullanıldığı için model 15. epoch'ta
tamamlanmıştır.

> `models\tsl_cnn.keras` yaklaşık 107 MB'dır ve GitHub'ın 100 MB'lık dosya
> sınırını aştığı için depoya eklenmez. Modeli `training\train.py` ile
> eğitin veya kendi eğittiğiniz modeli `models\model_info.json` ile aynı
> klasöre kopyalayın. `models\hand_landmarker.task` (7,6 MB) depoda vardır;
> demo ilk açılışta hazırdır.

### Bu makinede alınan sonuç (13.12.2026)

- 15 epoch, batch 64, yaklaşık 50 dakika
- **Doğrulama doğruluğu: %98,58** (5.412 görsel)
- İlk-3 doğruluk: %99,69
- En zayıf sınıf: V (%91,7 geri çağırma); sınıfların çoğu %99–100
- Model: `models\tsl_cnn.keras`, ayrıntılar: `results\metrics.json`,
  `results\confusion_matrix.png`

### B kalibrasyonu (webcam'de B'nin tanınması)

Veri setindeki B görüntülerinde iki el de O şeklindedir ve ön kollar
**yukarıdan** girer (O'lar aşağıda). Webcam karşısında B çoğu zaman doğal
olarak dikey aynası şeklinde yapılır: eller aşağıdan gelir, O'lar yukarıdadır.
CNN yalnızca veri setindeki yönü öğrendiği için doğrulamada normal B %99,0
iken dikey aynalı B %29,75 çıkıyordu; canlı B kaydında model B yerine E/A/H
diyordu.

`training\calibrate_b.py` evrişim katmanlarını ve `fc1_relu` özelliklerini
dondurup yalnızca sınıflandırma başlığını (`fc2` ... `classification`) şu
verilerle yeniden eğitir:

- 22 sınıfın tamamından seçilmiş veri seti görselleri (diğer sınıfların
  doğruluğu korunur),
- diğer sınıfların %74 ölçekle çerçeve içine küçültülmüş varyantları
  (varsayılan `--other-pad 1`; küçük/framed E ve H gibi harflerin B'ye
  kaymasını engeller),
- veri setindeki B görselleri ve **dikey aynaları** (B iki yönde de öğrenilir),
- demoda `b` tuşuyla kaydettiğiniz B kareleri (`results\b_capture_*`
  klasörlerinden otomatik bulunur; 4 ayna/180° varyantı ve demoyla aynı 7
  kırpma hattı kullanılır).

```powershell
# results\b_capture_* klasörlerini otomatik bulur, models\tsl_cnn.keras'ı günceller
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\calibrate_b.py

# Belirli kayıt klasörüyle veya kayıt olmadan
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\calibrate_b.py --captures results\b_capture_20261216_131500
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\calibrate_b.py --captures

# İsteğe bağlı ayarlar (varsayılan değerler)
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\calibrate_b.py --epochs 35 --user-weight 2 --other-pad 1 --other-train 120 --b-train 400 --learning-rate 5e-4
```

İlk çalıştırmada özgün model `models\tsl_cnn.base.keras` olarak yedeklenir;
sonraki kalibrasyonlar bu yedekten başlar, böylece düzeltmeler üst üste
birikmez. Rapor `results\b_calibration.json` dosyasına yazılır. Demo varsayılan
olarak `models\tsl_cnn.keras` dosyasını yüklediği için ek ayar gerekmez.
Özgün modele dönmek için:

```powershell
copy models\tsl_cnn.base.keras models\tsl_cnn.keras
```

Bu makinede ölçülen sonuçlar (ayrılmış 620 görsel: 21 sınıf × 20 + 100 B
görseli iki yönde):

| Test | Önce (özgün model) | Sonra (kalibre başlık) |
| --- | --- | --- |
| Veri seti doğrulama, merkez kırpma | B normal %99,0, B dikey ayna %29,75 | Genel %99,19, B normal %100, B ayna %99, B olmayan → B 1/420 |
| Veri seti doğrulama, demo 7 kırpma | — | Genel %98,87, B normal %100, B ayna %99, B olmayan → B 1/420 |
| Canlı B kaydı (10 kare, 7 kırpma) | E/A/H, B değil | B ilk-1 %100, ortalama B olasılığı %100 |
| Canlı kayıt çapraz doğrulaması (5+5 kare) | — | İki katmanda da B %100 |

22 harfli webcam simülasyonu kalibrasyondan sonra da **22/22**; boş kare
testi **0 harf**. Bu B kalibrasyonu bu CPU'da yaklaşık 2 dakika sürer.

### Tüm harfleri kendi kameranıza kalibre etme (canlı kayıt)

B kalibrasyonu yalnızca B'yi düzeltir. Alfabenin tamamını kendi el
pozisyonunuz, ölçeğiniz, ışığınız ve arka planınızla kalibre etmek için kısa
etiketli bir canlı kayıt alın:

```powershell
# Yönlendirmeli 22 harf kaydı (~2 dakika; sağ panelde büyük harf + veri seti örneği)
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\collect_live.py

# Yalnızca belirli harfleri yeniden kaydetmek için
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\collect_live.py --classes "Z,E,G,H,P,S"

# Kayıtları veri setiyle birleştirip models\tsl_cnn.keras'ı güncelleyin
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\calibrate_live.py
```

`collect_live.py` her harf için ekranın sağ panelinde harfi büyük yazar ve
veri setindeki örnek görseli gösterir; örnek, aynalı selfie önizlemesiyle
uyuşması için yatay aynalıdır. "HAZIR OL" (~1,8 sn) sırasında örneğe bakın,
"ŞİMDİ YAP!" (~2,2 sn) yazınca işareti yeşil kutuda yapıp sabit tutun.
Kayıt `results\live_capture_<tarih>\<harf>\frame_XX.jpg` olarak yazılır
(harf başına varsayılan 10 tam kare) ve `metadata.json` hangi klasörün hangi
harfe ait olduğunu saklar; `results\` git'e girmediği için depoya eklenmez.
Kaçırdığınız harfi `--classes A` gibi yalnızca o harfle yeniden çekebilirsiniz.
`calibrate_live.py` tüm `results\live_capture_*` klasörlerini ve eski
`results\b_capture_*` B kayıtlarını otomatik bulur; yanlış/boş çekilmiş bir
klasörü silin veya `--captures` ile açıkça seçin.

`calibrate_live.py` evrişim katmanlarını ve `fc1_relu` özelliklerini dondurup
yalnızca sınıflandırma başlığını veri seti + sizin karelerinizle yeniden
eğitir:

- veri setinden tüm 22 sınıfın görselleri, B'nin dikey aynası ve diğer
  sınıfların %74 ölçekli çerçeveli varyantları (`--other-pad 1`),
- canlı kareler yatay aynalı (her sınıf), B ayrıca dikey aynalı ve 180°
  dönmüş varyantlarıyla; 7 kırpmanın her biri ayrı örnek (`--user-weight 2`).

Varsayılan `models\tsl_cnn.keras` yazılırken başlangıç modeli
`models\tsl_cnn.base.keras` olur; böylece kalibrasyonlar üst üste birikmez.
Rapor `results\live_calibration.json` dosyasına yazılır. Canlı doğruluk
**kare bölmeli çapraz doğrulamadır**: her harfin çift indisli kareleriyle
eğitilip tek kareler değerlendirilir, sonra tersi yapılır; yani raporlanan
her kare eğitimde görülmemiştir. Bu makinedeki canlı kayıtla alınan sonuçlar
(22 sınıf × 10 kare + eski B kaydı = 230 kare, 35 epoch, bu CPU'da yaklaşık 5
dakika):

| Test | Sonuç |
| --- | --- |
| Veri seti doğrulama, merkez kırpma (620 görsel) | Genel %99,35; B normal %100, B dikey ayna %99, B olmayan → B 0/420 |
| Veri seti doğrulama, demo 7 kırpma topluluğu | Genel %98,55; B normal %100, B dikey ayna %99, B olmayan → B 0/420 |
| Canlı kare bölmeli çapraz doğrulama (230 dışarıda kare) | %99,1; A, B, C…Ç sınıflarının tamamı ≥%90 (F ve P %90; yalnızca birer hata F→H, P→K) |
| 22 sınıfın canlı karelerinin demo makinesinden tekrarı | 22/22 harf gösterildi; boş/elsiz karelerde 0 harf |

Canlı kalibrasyon B'nin iki yönünü de öğrendiği için `calibrate_b.py` yerine
geçer; canlı kalibrasyondan sonra `calibrate_b.py` çalıştırmayın (başlığı
yalnızca B'ye göre yeniden yazar). Varsayılan ayarlar: `--epochs 35
--user-weight 2 --other-pad 1 --learning-rate 5e-4`; kare bölmeli CV raporunu
atlayıp daha hızlı eğitim için `--no-cv`, belirli kayıtlar için `--captures
results\live_capture_...` kullanın.

## 4. Değerlendirme

```powershell
# Eğitimdeki %20 doğrulama ayrımı üzerinde (aynı tohum)
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe evaluation\test.py

# Ayrı test klasörü (dataset\test gibi; sınıf klasörleri içermeli)
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe evaluation\test.py --data-dir dataset\test --split 0
```

Sonuçlar: `results\metrics.json`, `results\classification_report.txt`,
`results\confusion_matrix.png`.

> `dataset` klasöründe train/test ayırımı varsa değerlendirmede
> `--data-dir dataset\test --split 0` kullanın. Ayrı test klasörü yoksa
> varsayılan doğrulama ayrımı, eğitimde kullanılan doğrulama kümesiyle
> aynıdır (bağımsız test değildir).

## 5. Webcam ile gerçek zamanlı tanıma

```powershell
cd "C:\Users\m1er2\OneDrive\Belgeler\Varsayılan Proje\Turkish-Sign-Language-Recognation-using-CNN-with-new-Alphabet-dataset"
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe realtime_demo\webcam_demo.py
```

İlk açılışta model ve el algılayıcı yüklenir, ısıtılır (yaklaşık 10–20 sn).
Pencere açıldığında tahminler hazırdır; ilk tahmin birkaç saniye içinde
görünür. Model arka planda saniyede yaklaşık 4 kez çalışır, kamera görüntüsü
30 FPS'e yakın akıcı kalır.

Sınıflandırma **7 kırpma** ile yapılır: 3 farklı ölçek ve 4 küçük kaydırma.
Böylece el hafifçe ortada değilse veya veri setindeki boyuttan biraz büyük/
küçükse de aynı harf kararlı çıkar. Ayrıca yeşil kutunun parlaklığı veri
seti ortalamasına (92.4) otomatik olarak çekilir. Bu düzeltme karanlık
karelerde B'yi %46'dan %100'e çıkarmıştır; `--no-auto-brightness` ile
kapatılabilir. El algılama önce ham ROI'de 192 px, sonra 160 px denenir;
hâlâ el bulunamazsa doğrusal parlaklık gerilmiş ve gölgeleri gamma ile
açılmış kopyalar (normal ve yatay aynalı, 160 px), ardından doygunluğu
artırılmış kopya (160 px) ve %2–98 yüzdelik kontrast germe (256 px) denenir.
Karanlık canlı kayıtlarda el algılama 220/220 karede el buldu; elsiz 10/10
karede ve boş video testinde 90/90 karede el algılanmadı.

### Ekrandaki işaretler

- **Yeşil kutu**: modelin sınıflandırdığı bölge.
- **Kesikli iç kutu ("ideal")**: veri setindeki el boyutu (kutunun yaklaşık
  %46'sı). Elinizi bu kutuya göre ayarlayın; omuzları ve arka planı kadrajda
  tutun.
- **Sağ üstteki küçük görüntü**: modelin en güvendiği ölçekte gördüğü kare.
- **Sol üst**: ekran FPS'i, görünen el sayısı, saniyedeki tahmin sayısı ve son
  çıkarım süresi.
- **Sol alt**: en olası 3 harf ve yüzdeleri.
- **Ana yazı**: kararlı tahmin. Aynı harf üst üste 2 tahminde doğrulanmadan
  ekrana gelmez; güven %65'in altındaysa veya ilk iki harf arasındaki fark
  %30'dan azsa "Kararsız" yazar. Bu eşikler yanlış harf göstermemek için
  yüksektir; `--min-confidence`, `--min-margin` ve `--confirm` ile değiştirilir.
- **El yok / Eller çok küçük / Elleri ortaya alın**: model bu kareyi
  sınıflandırmaz. Yazıyı düzeltip elinizi yeşil kutunun ortasına getirin.
- **Tekrar özeti**: çıkışta hangi harfin kaç kez ve yaklaşık ne kadar süre
  gösterildiği yazdırılır. Takılıp tekrarlayan harfleri buradan görebilirsiniz.

### İki elli harfler

Veri setinde **A, B, D, F, G, H, K, M, N, R, S, T, Z** iki elle; **C, Ç, E, I,
L, O, P, U, V** tek elle yapılır.

**B resmi TİD işareti iki ellidir:** iki el de O şeklinde (başparmak ucu ile
işaret parmağı ucu birleşik, diğer parmaklar kıvrık) ve eller yan yana tutulur.
Tek elli düz B başka bir işarettir; bu veri setinde yoktur, bu yüzden model onu
B olarak tanımaz. Veri seti fotoğraflarında kollar yukarıdan girer; webcam'de
B'yi aşağıdan/yukarıda O'lar olacak şekilde yaparsanız bu dikey aynadır ve
`training\calibrate_b.py` her iki yönü de öğrenir. Köşedeki "B referans" küçük
görseli ve `h` tuşu doğru şekli gösterir. İki elli bir harf gösterilirken
yalnızca bir el algılanırsa ekranda "iki elle yapılır" notu çıkar; birleşik
işaretlerde algılayıcı bazen tek el görebilir.

B tanıma için ilk kez veya yeni bir kamera/ışıkla sorun yaşarsanız B yaparken
`b` tuşuna basıp 10 kare kaydedin, sonra `training\calibrate_b.py` komutunu
çalıştırın; kayıt otomatik bulunur ve demo bir sonraki açılışta kalibre modeli
kullanır.

### Tuşlar

| Tuş | İşlev |
| --- | --- |
| `q` / `ESC` | Çıkış |
| `s` | Ekran görüntüsünü `results\webcam_*.jpg` olarak kaydet |
| `b` | O anki işaretten 10 kare + tahmin kaydet (B teşhisi) |
| `c` | "Model ne görüyor" önizlemesini aç/kapat |
| `h` | Alfabe / B referans sayfasını aç |
| `+` / `=` | Yeşil kutuyu küçült (yakınlaştır) |
| `-` / `_` | Yeşil kutuyu büyüt (uzaklaştır) |

### Doğruluk ipuçları

- Tahmin **aynasız** kamera görüntüsünden yapılır; ekran yalnızca doğal
  "selfie" görünümü için aynalıdır. `--no-mirror` ekranı da aynasız yapar.
- Eliniz kutuda küçük kalıyorsa yaklaşın veya `+` ile kutuyu küçültün. El
  kutuyu dolduruyorsa uzaklaşın veya `-` ile kutuyu büyütün.
- Elinizi kameraya çok yaklaştırıp yalnızca avucu göstermeyin; model el,
  kol, gövde ve arka plan bütününden öğrendi.
- İki elli harflerde iki el de yeşil kutunun içinde olsun.
- Arka ışık ve çok karanlık ortam doğruluğu düşürür; yüzünüz ve eliniz eşit
  aydınlansın.

### Ayarlar

```powershell
# Farklı kamera ve başlangıç kutusu
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe realtime_demo\webcam_demo.py --camera 1 --roi 0.85

# Daha sık tahmin (daha fazla CPU) / daha rahat
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe realtime_demo\webcam_demo.py --interval 0.2
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe realtime_demo\webcam_demo.py --interval 0.4
```

- `--roi 0.85`: başlangıç kutusu (küçük değer = daha yakın). Canlı olarak
  `+` / `-` ile de değiştirilir.
- `--roi-y 0.1`: kutuyu aşağı kaydırır (negatif = yukarı).
- `--min-confidence 0.65`: "Kararsız" güven eşiği (varsayılan 0.65).
  Yükseltirseniz yanlış harf azalır, "Kararsız" çoğalır.
- `--min-margin 0.30`: birinci ve ikinci harf arasındaki minimum fark
  (varsayılan 0.30). Yükseltirseniz benzer harflerin karışması azalır.
- `--confirm 2`: yeni harfin ekrana gelmesi için gereken ardışık tahmin sayısı
  (varsayılan 2). `3` daha kararlı ama biraz daha yavaş tepki verir.
- `--threads 1`: varsayılan. `2` bazı makinelerde hızlandırabilir.
- `--width 640 --height 480`: kamera çözünürlüğü. Çok yavaşsa
  `--width 480 --height 360` deneyin.
- `--no-guide`: kesikli hedef kutuyu gizler.
- `--no-hand-gate`: el algılamayı kapatır (yalnızca sorun ayıklamak için;
  boş karelerde yanlış harf üretebilir).

### Tek görsel üzerinde test

```powershell
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe realtime_demo\webcam_demo.py --image "C:\yol\el_fotografi.jpg" --save results\deneme.jpg
```

Sonuç konsola yazılır, en olası 5 harf listelenir ve işaretlenmiş görsel
`results\deneme.jpg` olarak kaydedilir.

### Video ile test / kayıt

```powershell
C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe realtime_demo\webcam_demo.py --video test.avi --record results\demo.avi --log-csv results\demo.csv
```

`--video` gerçek zamanlı hızda oynatılır; `--fast` ile beklemeden işlenir.
`--no-window` pencere açmadan çalıştırır (ölçüm/test için).

## 6. Dosya düzeni (eklenen kod)

```
models\cnn_model.py          Makaledeki CNN mimarisi
training\train.py            Eğitim
training\calibrate_b.py      B başlık kalibrasyonu (webcam B yönü)
training\collect_live.py     Yönlendirmeli 22 harf canlı webcam kaydı
training\calibrate_live.py   Veri seti + canlı kayıtlarla başlık kalibrasyonu
training\config.yaml         Ayarlar
evaluation\test.py           Metrikler + karmaşıklık matrisi
realtime_demo\webcam_demo.py Webcam / tek görsel demosu
realtime_demo\hand_tracker.py MediaPipe el algılama (boş kare filtresi)
utils\dataset.py             Veri seti yardımcıları
utils\download_dataset.py    Dropbox'tan indirme + açma
requirements-win.txt         Windows için minimal bağımlılıklar
```

## 7. Sorun giderme

- **`tensorflow` bulunamadı / `ModuleNotFoundError`**: Yanlış Python'u
  kullanıyorsunuz. Komutun başına
  `C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe` yazın.
- **`Could not find class folders`**: `dataset` içinde her harf için ayrı
  klasör olmalı. Arşiv ekstra bir klasörle açıldıysa betik bunu otomatik
  bulur; train/test yapısı varsa `dataset\train` gösterin.
- **Webcam açılmıyor**: Kamerayı kullanan başka uygulamayı kapatın,
  `--camera 1` deneyin, Windows Ayarlar > Gizlilik > Kamera iznini kontrol
  edin.
- **Demo yavaş / pencerede donma**: Model ilk açılışta ısıtılır; birkaç saniye
  normaldir. Sonrasında `--threads 1`, `--interval 0.35`,
  `--width 480 --height 360` deneyin ve arka plandaki ağır uygulamaları
  kapatın.
- **Tahminler yanlış**: Elinizi kesikli "ideal" kutuya göre ayarlayın; çok
  yakın/çok uzaksanız `+` / `-` ile kutu boyutunu değiştirin. Yalnızca avucu
  göstermeyin, omuz/kol/arka plan da görünsün. Işık yetersizse veya arka ışık
  varsa düzeltin. Tahmin aynasız görüntüden yapılır; ekranın aynalı olması
  normaldir. İki elli harflerde iki eli de gösterin; B'yi tek elle yapmayın.
- **Sürekli aynı harf / boş karede harf**: Güncel sürüm el algılamazsa harf
  üretmez. "El yok" yazıyorsa elleri kameraya gösterin. "Eller çok küçük"
  yazıyorsa yaklaşın veya `+`; "Elleri ortaya alın" yazıyorsa elleri yeşil
  kutunun ortasına getirin. Çıkıştaki "Tekrar özeti" hangi harflerin takılı
  kaldığını gösterir.
- **B tanınmıyor**: Veri setindeki B, iki elin O şeklinde (başparmak ucu
  işaret parmağına değecek biçimde) yan yana tutulduğu iki elli işarettir.
  Tek elli düz B bu veri setinde yoktur; model onu B olarak tanımaz. İki eli
  de yeşil kutuda, birbirine yakın tutun ve `h` ile referansı karşılaştırın.
  Yalnızca bir el görünüyorsa ekranda "iki elle yapılır" notu çıkar.
  Veri seti fotoğraflarında kollar yukarıdan girer, webcam'de ise B sıklıkla
  dikey aynası şeklinde (O'lar yukarıda, kollar aşağıdan) yapılır; model önce
  bu yönü öğrenmemişti. B yaparken `b` tuşuna basın: 10 tam kare, 10 ROI
  kırpması ve modelin ilk 3 tahmini `results\b_capture_*` altına kaydedilir.
  Sonra `C:\Users\m1er2\venvs\tsl-cnn\Scripts\python.exe training\calibrate_b.py`
  komutunu çalıştırın; kayıt otomatik bulunur, model kalibre edilir ve demo
  bundan sonra varsayılan olarak kalibre modeli kullanır. Özgün model
  `models\tsl_cnn.base.keras` olarak yedeklenir; geri dönmek için bu dosyayı
  `models\tsl_cnn.keras` üzerine kopyalayın. Tüm harfleri canlı karelerle
  kalibre ettiyseniz (`training\collect_live.py` + `training\calibrate_live.py`)
  `calibrate_b.py` çalıştırmayın; başlığı yalnızca B'ye göre yeniden yazar.
- **`Trained model not found`**: Önce `training\train.py` ile modeli eğitin
  veya `models\tsl_cnn.keras` ile `models\model_info.json` dosyalarının
  yerinde olduğunu kontrol edin.
- **Bellek hatası**: `--batch-size 64` veya `32` deneyin.
- **Eğitim çok yavaş**: Normaldir (CPU). `--epochs 30` ile deneyin; demo
  için ilk epoch'tan sonra kaydedilen model de kullanılabilir.
- **`requirements.txt` kurulumu başarısız**: O dosya Kaggle ortamından
  alınmış tam bir `pip freeze` listesidir; kullanmayın. Bunun yerine
  `requirements-win.txt` kullanın (paketler zaten kurulu).
