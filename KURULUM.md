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
kapatılabilir. El algılama her zaman ham görüntüde yapılır; MediaPipe eli
göremezse parlaklaştırılmış kopyada bir kez daha denenir.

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
  ekrana gelmez; güven %35'in altındaysa veya ilk iki harf arasındaki fark
  %10'dan azsa "Kararsız" yazar.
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
B olarak tanımaz. Köşedeki "B referans" küçük görseli ve `h` tuşu doğru şekli
gösterir. İki elli bir harf gösterilirken yalnızca bir el algılanırsa ekranda
"iki elle yapılır" notu çıkar; birleşik işaretlerde algılayıcı bazen tek el
görebilir.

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
- `--min-confidence 0.45`: "Kararsız" eşiğini yükseltir; yanlış harf azalır,
  "Kararsız" çoğalır.
- `--min-margin 0.15`: birinci ve ikinci harf arasındaki minimum farkı
  yükseltir; benzer harflerin karışmasını azaltır.
- `--confirm 3`: yeni harfin ekrana gelmesi için 3 ardışık tahmin ister;
  daha kararlı ama biraz daha yavaş tepki verir.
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
  B hâlâ yanlış çıkıyorsa B yaparken `b` tuşuna basın: 10 tam kare, 10 ROI
  kırpması ve modelin ilk 3 tahmini `results\b_capture_*` altına kaydedilir.
- **`Trained model not found`**: Önce `training\train.py` ile modeli eğitin
  veya `models\tsl_cnn.keras` ile `models\model_info.json` dosyalarının
  yerinde olduğunu kontrol edin.
- **Bellek hatası**: `--batch-size 64` veya `32` deneyin.
- **Eğitim çok yavaş**: Normaldir (CPU). `--epochs 30` ile deneyin; demo
  için ilk epoch'tan sonra kaydedilen model de kullanılabilir.
- **`requirements.txt` kurulumu başarısız**: O dosya Kaggle ortamından
  alınmış tam bir `pip freeze` listesidir; kullanmayın. Bunun yerine
  `requirements-win.txt` kullanın (paketler zaten kurulu).
