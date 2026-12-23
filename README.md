# ZeroX · FET445
Hüseyin KABA · 23040301086

## Araştırma

En az 50 yorumlu Steam oyunlarında %80 olumlu yorum eşiği araştırıldı. Nihai Random Forest modeli bağımsız testte %66,60 Macro F1 elde etti. Notebook ve Python dosyası aynı analizin iki biçimidir. Sadece birini çalıştırın.

## Çalıştırma

1. Python 3.11 veya 3.12 ile boş bir ortam açın. Paketleri `python -m pip install -r requirements.txt` ile kurun. Jupyter kullanıyorsanız `HuseyinKaba_23040301086_ZeroX_FET445_1.ipynb` dosyasını açıp tüm hücreleri sırayla çalıştırın.
2. [Fronkon Games veri setindeki](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) games.csv dosyasını çalışma klasörüne koyun veya ZEROX_CSV değişkenini dosya yoluna ayarlayın. Yerel dosya yoksa KaggleHub güncel sürümü indirmeyi dener. Bu işlem internet ve gerekirse Kaggle hesabı gerektirir.
3. Komut satırı seçeneği için `python HuseyinKaba_23040301086_ZeroX_FET445_1.py` çalıştırın. Grafik penceresi açılırsa sonraki adıma geçmek için kapatın. Başsız çalıştırmak için MPLBACKEND değişkenine Agg değerini verin. Çıktılar aynı klasöre kaydedilir. Önceki dosyaları korumak için boş bir çalışma dizini kullanın.

## Sonuçları kontrol etme

- 1–7. bölümler 156.468 × 46 ham tabloyu 30.322 oyuna indirir. AppID sırası ve 42 tohumu ile tabakalı ayrım 24.257 eğitim ve 6.065 test gözlemi verdi.
- 8–15. bölümlerde eğitim grafikleri, beş katlı karşılaştırma, parametre aramaları ve TF-IDF deneyi yer alır. ZeroX_Akademik_Performans_Tablosu.csv kat ortalamalarını ve örnek standart sapmaları verir. GridSearchCV özetlerindeki standart sapma ise popülasyon tanımını kullanır.
- 16–18. bölümlerde sabit modelin tek test tahmininden ZeroX_Test_Tahminleri.csv, ZeroX_Nihai_Test_Sonuclari.csv, ZeroX_Feature_Importance.csv ve ZeroX_Hata_Analizi.csv üretilir. Kayıtlı matris TN 1430, FP 1266, FN 671, TP 2698. Teste bakarak ayar seçmeyin.
- Kaynak sürüm kimliği ilk çalışmada kaydedilmedi. Tekrar çalıştırıldığında yazılan SHA-256 değerini ve CSV sürümünü saklayın. Boyut eşleşmesi tek başına sürüm eşitliğini kanıtlamaz. Güncel verilerde sayılar değişebilir. Metin ve kayıtlı çıktılar ilk Colab çalışmasına aittir.
- Gereksinim sürümleri yerel deneme ortamına aittir. Kod akışı 1.200 sentetik satır, azaltılmış ağaç sayıları ve tek işlemle denendi. Orijinal verideki deney sonuçları Colab çalışmamdan alınmıştır. KaggleHub indirmesi denenmedi.
- Yedek ZIP çalışma sırasında bölüm 13'te oluşturulur. Sonraki CSV dosyaları ayrıca kaydedilir. Joblib modelleri özel Python fonksiyonlarına bağlıdır. Güvenilir bir kaynaktan aldığınız modeli açarken aynı fonksiyon tanımlarını yükleyin.

Kaynaklar ve yöntem sınırlılıkları defterin sonundadır. Ham veri, rapor ve sunum bu kod paketinde yer almaz.

## Ek karşılaştırma
Son hücre ANOVA F ve Extra Trees deneylerini aynı katlarda yürütür. Test kümesini yeniden puanlamaz. Yalnızca daha önce kaydedilen nihai Random Forest test skorları tabloda yer alır. Son hücre sekizden fazla adayın tüm katlarını tekrar eğittiği için zaman alabilir. Ekip karşılaştırma tablosu ve seçim sıklığı kaydedilmiş Colab çıktılarından dışarı aktarıldı. Tekrar çalıştırıldığında kat bazlı ayrıntılar ZeroX_Ek_Katlar.csv ve ZeroX_Secilenler.csv dosyalarına yazılır.
