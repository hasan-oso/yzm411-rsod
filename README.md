# YZM 411 - Uydu Görüntülerinde Nesne Tespiti (RSOD)

**Hasan Oso - 230212925** (bireysel çalışma)
Ders: YZM 411 Bilgisayarlı Görü - Öğr. Gör. Melisa Gözet

Uçak, petrol tankı, spor sahası ve üst geçit sınıflarının tespiti. Öznitelik çıkarıcılar sıfırdan tasarlanmıştır (hazır ağırlık yoktur); tespit başlığı torchvision Faster R-CNN'dir.

## Modeller

| Model | Açıklama | Anchor boyutları |
|---|---|---|
| A | 5 evrişimli temel CNN, adım 16 | 16-256 |
| B | Sığ (80x80) ve derin (40x40) haritaların 1x1 evrişimle birleştirilmesi, adım 8 | 16-256 |
| C | B modeli, küçültülmüş anchor boyutları (doğrulama hipotezi) | 8-128 |

## Sonuçlar (mAP@0.5)

| Model | Doğrulama | Test | Test kesinlik | Test duyarlılık | Parametre | ms/görüntü (L4) |
|---|---|---|---|---|---|---|
| A | 0,889 | 0,839 | 0,926 | 0,784 | 15 509 892 | 9,99 |
| **B (seçilen)** | **0,923** | **0,884** | 0,920 | 0,839 | 15 641 220 | 9,05 |
| C | 0,899 | 0,863 | 0,947 | 0,814 | 15 641 220 | 8,85 |

Model seçimi yalnız doğrulama mAP@0.5 ile yapılmıştır. C hipotezi (küçük nesne duyarlılığını artırma) testte doğrulanmamıştır.

## Kurulum

Python 3 ve aşağıdaki paketler gerekir (deneyde Python 3.13, NVIDIA L4 kullanılmıştır):

```bash
pip install -r requirements.txt
```

## Eğitim ve değerlendirme

Önerilen yol Google Colab'dır: `YZM411_RSOD.ipynb` dosyasını açın, `Çalışma zamanı > L4 GPU` seçin ve `Tümünü çalıştır` deyin. Defter sırasıyla veriyi indirir, temizler, ayırır, A/B/C modellerini eğitir ve değerlendirir. Kesilirse yeniden çalıştırıldığında son epoch'tan sürer.

Yerel bir GPU'da (Jupyter gerekir):

```bash
pip install jupyter nbconvert
jupyter nbconvert --to notebook --execute YZM411_RSOD.ipynb --output calistirilan.ipynb
```

## Çıkarım (yeni görüntü)

```bash
python tespit.py goruntu.jpg                 # seçilen model (B), eşik 0,45
python tespit.py goruntu.jpg --model A
python tespit.py goruntu.jpg --model C --esik 0.5
```

Sonuç `tespit_sonucu.png` dosyasına yazılır.

## Veri

RSOD: <https://github.com/RSIA-LIESMARS-WHU/RSOD-Dataset->
Kullanılan sürüm: <https://www.kaggle.com/datasets/hoseinyousefiya/rsod-dataset-original> (Apache 2.0, 936 görüntü, 7400 nesne). Veri depoya eklenmemiştir; defter indirir. Ayrım listesi: `outputs/tables/veri_ayrimi.csv` (seed=411).

## Depo yapısı

| Yol | İçerik |
|---|---|
| `YZM411_RSOD.ipynb` | Tüm deney kodu ve Colab çıktıları |
| `tespit.py` | Tek görüntüde tespit |
| `weights/` | A, B, C en iyi ağırlıkları (doğrulama mAP@0.5) |
| `outputs/logs/` | Eğitim kayıtları |
| `outputs/tables/`, `outputs/figures/` | Çizelgeler ve şekiller |
| `rapor/` | Rapor (DOCX ve PDF) |

## Görev paylaşımı

Bireysel çalışma: Hasan Oso. Kod, rapor ve bu dosyanın taslağı yapay zekâ aracı (Claude Code) desteğiyle hazırlanmıştır; ayrıntı raporun EK-3 bölümündedir.

## Bilinen sınırlılıklar

- Bazı görüntülerde etiketlenmemiş küçük uçak ve tanklar vardır.
- Her model tek seed ile bir kez eğitilmiştir.
