# ZeroX · Steam oyunları ne zaman çok olumlu karşılanıyor?

FET445 Veri Madenciliği dönem projesi  
Hüseyin KABA · 23040301086

**Video:** https://youtu.be/VeLQGc-mZgM  
**Rapor:** [HuseyinKaba_23040301086_ZeroX_FET445_ProjectReport.pdf](HuseyinKaba_23040301086_ZeroX_FET445_ProjectReport.pdf)  
**Sunum:** [HuseyinKaba_23040301086_ZeroX_FET445_Presentation.pptx](HuseyinKaba_23040301086_ZeroX_FET445_Presentation.pptx)

## Proje

Bir Steam oyununun mağaza bilgilerine (fiyat, tür, platform, dil desteği gibi) bakarak oyunun çok olumlu karşılanıp karşılanmayacağını tahmin ediyoruz. "Çok olumlu", en az 50 yorum almış bir oyunda olumlu yorum oranının %80 veya üstü olması demek.

Veri: [Steam Games Dataset, Fronkon Games (Kaggle)](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset). 156.468 oyundan en az 50 yorumu olan 30.322 oyun kullanıldı. Bunların 24.257'si eğitim, 6.065'i test için ayrıldı.

## Sonuç

Seçilen model Random Forest. Test kümesi model seçiminde kullanılmadı.

| Ölçüt | Çapraz doğrulama | Test | Çoğunluk modeli (test) |
|---|---:|---:|---:|
| Doğruluk | %68,26 | %68,06 | %55,55 |
| Macro F1 | %66,82 | %66,60 | %35,71 |
| ROC-AUC | 0,7444 | 0,7463 | 0,5000 |
| Average Precision | 0,7717 | 0,7790 | 0,5555 |

Beş katlı çapraz doğrulamada modellerin karşılaştırması:

| Model | Macro F1 |
|---|---:|
| Random Forest | %66,82 |
| Lojistik regresyon + TF-IDF | %66,58 |
| Extra Trees | %65,81 |
| Lojistik regresyon | %64,48 |
| Karar ağacı | %62,81 |
| Çoğunluk modeli | %35,71 |

Model çok olumlu oyunların %80,08'ini, diğer oyunların %53,04'ünü doğru buldu.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `HuseyinKaba_23040301086_ZeroX_FET445.ipynb` | Çalıştırılmış defter. Kod, grafikler ve yorumlar burada |
| `HuseyinKaba_23040301086_ZeroX_FET445.py` | Aynı kodun Python dosyası |
| `HuseyinKaba_23040301086_ZeroX_FET445_ProjectOutline.pdf` | Proje önerisi |
| `HuseyinKaba_23040301086_ZeroX_FET445_ProjectReport.pdf` | Final raporu |
| `HuseyinKaba_23040301086_ZeroX_FET445_Presentation.pptx` | Sunum slaytları |
| `HuseyinKaba_23040301086_ZeroX_FET445_Presentation.mp4` | Sunum videosu |
| `ZeroX_Ekip_Karsilastirma.csv` | Bütün modellerin sonuç tablosu |
| `ZeroX_Secim_Sikligi.csv` | ANOVA F ile seçilen özniteliklerin kaç katta seçildiği |
| `ZeroX_Veri_Sozlugu.csv` | Sütunların açıklamaları |
| `requirements.txt` | Gerekli paketler |

## Çalıştırma

Sonuçları görmek için defteri açmak yeterli, çıktılar içinde kayıtlı. Yeniden çalıştırmak Colab'da bir saatten uzun sürebilir.

**Google Colab:** Defteri yükleyin ve hücreleri sırayla çalıştırın. Veri Kaggle'dan otomatik indirilir.

**Bilgisayarda:** Python 3.11 veya üstü gerekir.

```
python -m pip install -r requirements.txt
python HuseyinKaba_23040301086_ZeroX_FET445.py
```

`games.csv` dosyasını aynı klasöre koyarsanız o kullanılır. Dosya başka yerdeyse yolunu `ZEROX_CSV` ortam değişkenine yazın. Dosya yoksa program veriyi Kaggle'dan indirmeyi dener. Python dosyası grafik penceresi açarsa devam etmesi için pencereyi kapatın.

Rastgelelik tohumu 42'dir. Kaggle'daki veri güncellenirse sonuçlar değişebilir. Kullanılan `games.csv` dosyasının SHA-256 değeri:

```
7ad4cf951d25c6799cd1fc7f76a46ffbdd02e9c8cef71bfe4574ac981787ab40
```

## Veri seti

Kullanılan `games.csv`, `veri` klasöründe sıkıştırılmış ve iki parçaya bölünmüş olarak duruyor (GitHub 100 MB'tan büyük dosya kabul etmiyor). Kaynak: [Steam Games Dataset, Fronkon Games](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset).

Açmak için iki parçayı da indirin.

- Windows: 7-Zip ile `games.csv.xz.001` dosyasına sağ tıklayıp çıkartın. Çıkan dosya `games.csv.xz` ise onu da bir kez daha çıkartın.
- Linux veya macOS: `cat veri/games.csv.xz.0* | xz -d > games.csv`

## Sınırlılıklar

- Sonuçlar yalnızca en az 50 yorum almış oyunlar için geçerlidir.
- Fiyat ve dil desteği gibi bilgiler çıkıştan sonra değişmiş olabilir.
- Random Forest eğitim verisinde çok daha yüksek sonuç aldı (%93,98), yani aşırı öğrenme eğilimi var.

Ayrıntılar ve kaynakça defterin sonundadır.
