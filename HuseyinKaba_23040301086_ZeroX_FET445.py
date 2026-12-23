# %% [markdown]
# # Steam oyunları ne zaman çok olumlu karşılanıyor?
# 
# **FET445 · Veri Madenciliği | ZeroX**  
# Hüseyin KABA · 23040301086
# 
# **Bağımsız test** · 6.065 oyun · %68,06 doğruluk · %66,60 Macro F1
# 
# Veri hazırlığı (1–8) → Modeller ve karşılaştırma (9–15) → Test ve hata analizi (16–18) → Sonuçlar (19–20)

# %% [markdown]
# ## 1. Araştırma sorusu ve çalışma ortamı
# 
# Bir Steam oyununun mağaza bilgileri, en az 50 yorum aldığı oyunlar arasında olumlu yorum oranının %80’e ulaşıp ulaşmadığını tahmin etmeye yeter mi? Burada “çok olumlu” sınıfını bu iki eşikle tanımlıyoruz.
# 
# **Çalıştırma**  
# Colab’da hücreleri sırayla çalıştırın. Yerel kullanımda paket listesi ve çalıştırma adımları README içinde yer alır. İlk tercih çalışma klasöründeki `games.csv` dosyasıdır. Dosya bulunamazsa KaggleHub indirmeyi dener. Tablolar ve grafikler bu defter çalıştırıldığında üretilir. Kaynak verinin yeni sürümlerinde sonuçlar değişebilir.

# %%
# Veri işleme ve matematiksel işlemler
import pandas as pd
import numpy as np

# Veri görselleştirme
import matplotlib.pyplot as plt
import seaborn as sns

# Veri seti indirme ve dosya işlemleri

import os
import re
import ast
import json
import zipfile
import hashlib
from pathlib import Path

from IPython.display import display

# Veri ön işleme
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline

# Metin işleme
from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    CountVectorizer
)

# Veri ayırma ve çapraz doğrulama
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

# Makine öğrenmesi modelleri
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Model değerlendirme metrikleri
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

# Genel ayarlar
RANDOM_STATE = 42
pd.set_option("display.max_columns", None)
sns.set_theme(style="whitegrid")

print("Tüm kütüphaneler başarıyla yüklendi.")

# %% [markdown]
# ## 2. Veri kaynağı ve kapsam
# 
# Fronkon Games tarafından yayımlanan Steam Games Dataset [1] kullanıldı. Kaydedilmiş çalışmada 156.468 satır ve 46 sütun vardı. Her satır tek bir AppID’ye karşılık geliyor. Öneri aşamasındaki kayıt sayısı farklıydı. İlk çalışmada sürüm kimliği kaydedilmediği için yeniden çalıştırmada veri dosyasının özeti yazdırılır.
# 
# **Kaynak ve lisans.** Veri seti, Steam API ve SteamSpy’den toplanan mağaza bilgilerini içerir [1]. Aynı yazarın Hugging Face sayfasında lisans MIT olarak belirtilmiştir; Kaggle sayfasında ayrı bir lisans yazmamaktadır.

# %%
# Yerel kopya varsa aynı veri sürümünü kullan
csv_path = Path(os.environ.get("ZEROX_CSV", "games.csv")).expanduser()
if not csv_path.is_file():
    if "ZEROX_CSV" in os.environ:
        raise FileNotFoundError(csv_path)
    import kagglehub
    csv_path = Path(kagglehub.dataset_download("fronkongames/steam-games-dataset")) / "games.csv"

digest = hashlib.sha256()
with csv_path.open("rb") as source:
    for block in iter(lambda: source.read(1048576), b""):
        digest.update(block)
print("Veri dosyası", csv_path, "SHA-256", digest.hexdigest())
df = pd.read_csv(csv_path, low_memory=False)
print("Ham veri boyutu", df.shape)
if df.shape != (156468, 46):
    print("Uyarı: Veri sürümü farklı olabilir. Kayıtlı sonuçlar değişebilir.")
if not df["AppID"].is_unique or df["AppID"].isna().any():
    raise ValueError("AppID alanını kontrol edin. Her oyun tek bir satırda yer almalıdır.")
display(df[["AppID","Name","Price"]].head())

# %%
# Veri setinin genel bilgileri
df.info()

# %% [markdown]
# ## 3. Veri tipleri ve eksik değerler

# %%
# Sütun isimleri ve veri türleri
column_info = pd.DataFrame({
    "Sütun Adı": df.columns,
    "Veri Türü": df.dtypes.values,
    "Benzersiz Değer Sayısı": df.nunique().values
})

display(column_info)

# %%
# Eksik değerlerin hesaplanması
missing_values = pd.DataFrame({
    "Eksik Değer Sayısı": df.isnull().sum(),
    "Eksik Değer Oranı (%)": (
        df.isnull().mean() * 100
    ).round(2)
})

# Büyükten küçüğe sıralama
missing_values = missing_values.sort_values(
    by="Eksik Değer Oranı (%)",
    ascending=False
)

# Eksik değer içeren sütunların gösterilmesi
display(missing_values[missing_values["Eksik Değer Sayısı"] > 0])

# %% [markdown]
# ### 3.1. Veri sözlüğü
# 
# İlk 46 satırda payda 156.468 ham kayıttır. Son satırda hedef yalnızca filtrelenmiş 30.322 oyunda tanımlıdır. Yüzdeler kayıtlı Colab çıktısına aittir.
# 
# | Alan | Açıklama | Tür | Birim veya kategori | Eksik (%) | Rol |
# |---|---|---|---|---:|---|
# | AppID | Oyun kimliği | kimlik | AppID | 0.0000 | Kimlik |
# | Name | Oyun başlığı | metin | oyun adı | 0.0026 | Dışarıda |
# | Release date | Yayın tarihi | tarih | takvim günü | 0.0000 | Öznitelik veya türetme girdisi |
# | Estimated owners | Tahmini sahip sayısı | sıralı | kişi aralığı | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Peak CCU | Eşzamanlı kullanıcı zirvesi | sayısal | kişi | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Required age | Yaş sınırı | sayısal | yıl | 0.0000 | Öznitelik veya türetme girdisi |
# | Price | Mağaza fiyatı | sayısal | USD | 0.0000 | Öznitelik veya türetme girdisi |
# | Discount | İndirim alanı | sayısal | kaynak değeri | 3.2697 | Dışarıda |
# | DLC count | Ek içerik sayısı | sayısal | adet | 0.0000 | Dışarıda |
# | About the game | Mağaza açıklaması | metin | serbest metin | 5.4714 | Öznitelik veya türetme girdisi |
# | Supported languages | Desteklenen diller | kategorik | dil listesi | 0.0000 | Öznitelik veya türetme girdisi |
# | Full audio languages | Seslendirme dilleri | kategorik | dil listesi | 0.0000 | Öznitelik veya türetme girdisi |
# | Reviews | İnceleme metni | metin | serbest metin | 91.7549 | Dışarıda – sonuç sonrası bilgi riski |
# | Header image | Kapak görseli | metin | URL | 0.0550 | Dışarıda |
# | Website | Web sitesi | metin | URL | 62.0472 | Öznitelik veya türetme girdisi |
# | Support url | Destek sayfası | metin | URL | 57.6425 | Öznitelik veya türetme girdisi |
# | Support email | Destek adresi | metin | e-posta | 16.5951 | Dışarıda |
# | Windows | Windows desteği | ikili | evet/hayır | 0.0000 | Öznitelik veya türetme girdisi |
# | Mac | Mac desteği | ikili | evet/hayır | 0.0000 | Öznitelik veya türetme girdisi |
# | Linux | Linux desteği | ikili | evet/hayır | 0.0000 | Öznitelik veya türetme girdisi |
# | Metacritic score | Metacritic değerlendirmesi | sayısal | puan | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Metacritic url | Metacritic sayfası | metin | URL | 97.2569 | Dışarıda |
# | User score | Kullanıcı değerlendirmesi | sayısal | puan | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Positive | Olumlu yorumlar | sayısal | adet | 0.0000 | Hedef hesabı – doğrudan sızıntı |
# | Negative | Olumsuz yorumlar | sayısal | adet | 0.0000 | Hedef hesabı – doğrudan sızıntı |
# | Score rank | Puan sıralaması | sıralı | sıra | 93.9016 | Dışarıda – sonuç sonrası bilgi riski |
# | Achievements | Başarım sayısı | sayısal | adet | 0.0000 | Öznitelik veya türetme girdisi |
# | Recommendations | Tavsiye sayısı | sayısal | adet | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Notes | Ek notlar | metin | serbest metin | 80.8932 | Dışarıda |
# | Average playtime forever | Ortalama toplam oyun süresi | sayısal | dakika | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Average playtime two weeks | Son iki haftada ortalama oyun süresi | sayısal | dakika | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Median playtime forever | Medyan toplam oyun süresi | sayısal | dakika | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Median playtime two weeks | Son iki haftada medyan oyun süresi | sayısal | dakika | 0.0000 | Dışarıda – sonuç sonrası bilgi riski |
# | Developers | Geliştiriciler | kategorik | firma adları | 5.4132 | Dışarıda |
# | Publishers | Yayıncılar | kategorik | firma adları | 5.7175 | Dışarıda |
# | Categories | Mağaza kategorileri | kategorik | etiket listesi | 5.7347 | Öznitelik veya türetme girdisi |
# | Genres | Oyun türleri | kategorik | tür listesi | 5.3934 | Öznitelik veya türetme girdisi |
# | Tags | Topluluk etiketleri | kategorik | etiket listesi | 46.4376 | Dışarıda – sonuç sonrası bilgi riski |
# | Screenshots | Ekran görüntüleri | metin | URL listesi | 3.8602 | Dışarıda |
# | Movies | Tanıtım videoları | metin | bağlantılar | 80.9175 | Dışarıda |
# | Initial price | Başlangıç fiyatı | sayısal | kaynak fiyat alanı | 79.1338 | Dışarıda |
# | Discount percent | İndirim yüzdesi | sayısal | % | 79.1338 | Dışarıda |
# | Content descriptors | İçerik tanımları | kategorik | tanım listesi | 95.7295 | Dışarıda |
# | Last updated | Son güncelleme | tarih | kaynak tarihi | 79.1338 | Dışarıda |
# | Uses AI | Yapay zekâ kullanım beyanı | kategorik | kaynak etiketi | 0.2224 | Dışarıda |
# | AI disclosure | Yapay zekâ açıklaması | metin | serbest metin | 85.3842 | Dışarıda |
# | iyi_karsilanma | En az 50 yorumda olumlu payı ≥ %80 | ikili | 0 / 1 | 0 | Hedef (30.322 oyun) |
# 
# **Türetilen öznitelikler** (eksik oranları eğitim kümesine aittir)
# 
# | Alan | Açıklama | Tür | Birim veya kategori | Eksik (%) | Rol |
# |---|---|---|---|---:|---|
# | Release_Year | Çıkış yılı | sayısal | yıl | 0.0000 | Türetilen öznitelik |
# | Release_Month | Çıkış ayı | sayısal | 1–12 | 0.0000 | Türetilen öznitelik |
# | Is_Free | Ücretsiz oyun | ikili | 0 / 1 | 0.0000 | Türetilen öznitelik |
# | Price_Log | log(1 + fiyat) | sayısal | log USD | 0.0000 | Türetilen öznitelik |
# | Language_Count | Desteklenen dil sayısı | sayısal | adet | 0.0000 | Türetilen öznitelik |
# | Audio_Language_Count | Seslendirme dili sayısı | sayısal | adet | 0.0000 | Türetilen öznitelik |
# | Has_Website | Web sitesi var | ikili | 0 / 1 | 0.0000 | Türetilen öznitelik |
# | Has_Support | Destek sayfası var | ikili | 0 / 1 | 0.0000 | Türetilen öznitelik |
# | Description_Length | Açıklama uzunluğu | sayısal | karakter | 0.0000 | Türetilen öznitelik |
# | Genre_Count | Tür sayısı | sayısal | adet | 0.2600 | Türetilen öznitelik |
# | Category_Count | Kategori sayısı | sayısal | adet | 0.5800 | Türetilen öznitelik |
# | Has_Achievements | Başarım var | ikili | 0 / 1 | 0.0000 | Türetilen öznitelik |
# | Platform_Count | Desteklenen platform sayısı | sayısal | 1–3 | 0.0000 | Türetilen öznitelik |
# 

# %% [markdown]
# ## 4. Tekillik ve geçerlilik

# %%
# Tamamen aynı olan kayıtların sayısı
print("Tekrarlanan satır sayısı:", df.duplicated().sum())

# Aynı oyun kimliğine sahip kayıtların sayısı
print("Tekrarlanan AppID sayısı:", df["AppID"].duplicated().sum())

# Benzersiz oyun sayısı
print("Benzersiz oyun sayısı:", df["AppID"].nunique())

# %%
# Orijinal veri setinin kopyalanması
df_clean = df.copy()

# Geçersiz yorum sayılarının kontrol edilmesi
print("Geçersiz Positive sayısı:",
      (df_clean["Positive"] < 0).sum())

print("Geçersiz Negative sayısı:",
      (df_clean["Negative"] < 0).sum())

# Geçersiz kayıtların çıkarılması
df_clean = df_clean[
    (df_clean["Positive"] >= 0) &
    (df_clean["Negative"] >= 0)
].copy()

print("Güncel kayıt sayısı:", len(df_clean))

# %% [markdown]
# ## 5. Örneklem ve hedef sınıf
# 
# 50 yorum eşiği 126.146 oyunu kapsam dışında bırakıyor. Kalan 30.322 oyun başlangıç verisinin %19,38’ini oluşturuyor. Tahminler bu alt kümeyle sınırlı.

# %%
# Toplam yorum sayısının hesaplanması
df_clean["Total_reviews"] = (
    df_clean["Positive"] + df_clean["Negative"]
)

# Filtreleme öncesi kayıt sayısı
before_filter = len(df_clean)

# En az 50 yoruma sahip oyunların seçilmesi
df_clean = df_clean[
    df_clean["Total_reviews"] >= 50
].copy()

# Filtreleme sonrası kayıt sayısı
after_filter = len(df_clean)

# Sonuçların görüntülenmesi
print("Filtreleme öncesi:", before_filter)
print("Filtreleme sonrası:", after_filter)
print("Çıkarılan oyun sayısı:", before_filter - after_filter)
print("Kalan veri oranı: %", round(
    after_filter / before_filter * 100, 2
))

# Örnek kayıtlar
display(df_clean[
    ["Name", "Positive", "Negative", "Total_reviews"]
].head(10))

# %%
# Olumlu yorum oranının hesaplanması
df_clean["Positive_ratio"] = (
    df_clean["Positive"] / df_clean["Total_reviews"]
)

# Hedef değişkenin oluşturulması
df_clean["iyi_karsilanma"] = (
    df_clean["Positive_ratio"] >= 0.80
).astype(int)

# Örnek kayıtların görüntülenmesi
display(df_clean[[
    "Name",
    "Positive",
    "Negative",
    "Total_reviews",
    "Positive_ratio",
    "iyi_karsilanma"
]].head(10))

# %%
# Hedef değişkendeki eksik değer kontrolü
print("Eksik hedef değeri:",
      df_clean["iyi_karsilanma"].isnull().sum())

# Benzersiz sınıfların kontrolü
print("Hedef sınıfları:",
      df_clean["iyi_karsilanma"].unique())

# Toplam kayıt sayısı
print("Toplam oyun sayısı:", len(df_clean))

# Hedef değişkenin veri türü
print("Veri türü:", df_clean["iyi_karsilanma"].dtype)

# %% [markdown]
# ## 6. Girdi seçimi ve veri sızıntısı
# 
# Yorum sayıları yalnızca hedefi hesaplamak için kullanıldı. Satış, kullanıcı puanı ve oynama süresi gibi yayın sonrası bilgileri model girdilerinden çıkardık. Kimlikler yalnızca sıralama ve kontrol amacı taşıyor.

# %%
# Modelde kullanılacak öznitelikler
selected_features = [
    "Release date",
    "Required age",
    "Price",
    "Achievements",
    "About the game",
    "Supported languages",
    "Full audio languages",
    "Website",
    "Support url",
    "Windows",
    "Mac",
    "Linux",
    "Developers",
    "Publishers",
    "Categories",
    "Genres"
]

# Bağımsız değişkenler
X = df_clean[selected_features].copy()

# Bağımlı değişken (hedef)
y = df_clean["iyi_karsilanma"].copy()

# Boyutların kontrol edilmesi
print("Bağımsız değişkenlerin boyutu:", X.shape)
print("Hedef değişkenin boyutu:", y.shape)
print("Seçilen öznitelik sayısı:", X.shape[1])

# İlk 5 kaydın görüntülenmesi
display(X.head())

# %%
# Veri sızıntısına neden olabilecek sütunlar
leakage_columns = [
    "Positive",
    "Negative",
    "Total_reviews",
    "Positive_ratio",
    "iyi_karsilanma",
    "User score",
    "Score rank",
    "Recommendations",
    "Peak CCU",
    "Estimated owners",
    "Metacritic score",
    "Reviews",
    "Tags",
    "Average playtime forever",
    "Average playtime two weeks",
    "Median playtime forever",
    "Median playtime two weeks"
]

# Model girdilerinin kontrol edilmesi
leakage_check = set(X.columns).intersection(leakage_columns)

if not leakage_check:
    print("Kontrol edilen sızıntı sütunları bulunmamaktadır.")
else:
    print("UYARI! Riskli sütunlar:", leakage_check)

# %% [markdown]
# ## 7. Bağımsız test kümesinin ayrılması
# 
# Sınıf oranları korunarak 24.257 oyun eğitime, 6.065 oyun teste ayrıldı. Model seçimi ve görsel incelemeler eğitim kümesinde yürütüldü.

# %%
# Tekrarlanabilirlik için oyunları AppID'ye göre sıralama
sorted_index = df_clean.sort_values("AppID").index

X = X.loc[sorted_index]
y = y.loc[sorted_index]

# Eğitim ve test kümelerinin oluşturulması
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# Veri kümelerinin boyutları
print("Eğitim verisi boyutu:", X_train.shape)
print("Test verisi boyutu:", X_test.shape)

print("Eğitim hedef boyutu:", y_train.shape)
print("Test hedef boyutu:", y_test.shape)

# %%
# Ortak kayıtların kontrol edilmesi
common_indices = X_train.index.intersection(X_test.index)

print("Ortak kayıt sayısı:", len(common_indices))

# Toplam kayıt kontrolü
print("Toplam kayıt sayısı:",
      len(X_train) + len(X_test))

# Veri bütünlüğünün doğrulanması
assert len(common_indices) == 0
assert len(X_train) + len(X_test) == len(X)
assert X_train.index.equals(y_train.index)
assert X_test.index.equals(y_test.index)

print("Veri ayrımı başarıyla tamamlandı.")

# %%
# Eğitim kümesindeki sınıf dağılımı
class_distribution = pd.DataFrame({
    "Oyun Sayısı": y_train.value_counts(),
    "Oran (%)": (
        y_train.value_counts(normalize=True) * 100
    ).round(2)
}).sort_index()

display(class_distribution)

# %% [markdown]
# ## 8. Eğitim verisinin keşifsel analizi
# 
# ### 8.1. Görselleştirme ayarları

# %%
# Görselleştirme ayarları
sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 120,
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Renk paleti
colors = ["#34495E", "#16A085"]

# Analiz için eğitim verisinin kopyalanması
eda_df = X_train.copy()
eda_df["iyi_karsilanma"] = y_train

print("EDA veri boyutu:", eda_df.shape)

# %% [markdown]
# ### 8.2. Sınıf dengesi

# %%
counts = y_train.value_counts().sort_index()
labels = ["Diğer", "Çok Olumlu"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Sütun grafiği
bars = axes[0].bar(
    labels,
    counts.values,
    color=colors,
    width=0.55
)

axes[0].set_title("Sınıflara Göre Oyun Sayısı")
axes[0].set_ylabel("Oyun Sayısı")
axes[0].set_ylim(0, counts.max() * 1.2)

axes[0].bar_label(
    bars,
    padding=5,
    fontsize=12,
    fontweight="bold"
)

# Halka grafiği
axes[1].pie(
    counts.values,
    labels=labels,
    autopct="%1.2f%%",
    colors=colors,
    startangle=90,
    wedgeprops={"width": 0.45, "edgecolor": "white"},
    pctdistance=0.78
)

axes[1].set_title("Sınıfların Yüzdesel Dağılımı")

axes[1].text(
    0, 0,
    f"{len(y_train):,}\nOyun",
    ha="center",
    va="center",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig("01_sinif_dagilimi.png", dpi=300,
            bbox_inches="tight")
plt.show()

# %% [markdown]
# Eğitim kümesinde bulunan 24.257 oyunun 13.472'si (%55,54)
# çok olumlu, 10.785'i (%44,46) ise diğer sınıfında yer almaktadır.
# 
# Sınıflar arasında ciddi bir dengesizlik bulunmamaktadır.
# Bu nedenle başlangıç aşamasında herhangi bir yeniden örnekleme
# yöntemi uygulanmasına ihtiyaç duyulmamıştır.
# 
# Model performansı değerlendirilirken her iki sınıfın başarısını
# dikkate alan Macro-F1 metriği de kullanılacaktır.

# %% [markdown]
# ### 8.3. Fiyat dağılımı

# %%
# Fiyatların istatistiksel özeti
display(eda_df["Price"].describe().round(2))

# Ücretsiz ve ücretli oyun sayıları
free_games = (eda_df["Price"] == 0).sum()
paid_games = (eda_df["Price"] > 0).sum()

print("Ücretsiz oyun sayısı:", free_games)
print("Ücretli oyun sayısı:", paid_games)

# Görselleştirme için %99'luk fiyat sınırı
price_limit = eda_df["Price"].quantile(0.99)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
sns.histplot(
    data=eda_df[eda_df["Price"] <= price_limit],
    x="Price",
    bins=40,
    color="#16A085",
    ax=axes[0]
)

axes[0].set_title("Oyun Fiyatlarının Dağılımı\n(99. yüzdeliğe kadar)")
axes[0].set_xlabel("Fiyat (USD)")
axes[0].set_ylabel("Oyun Sayısı")

# Ücretsiz ve ücretli oyunlar
bars = axes[1].bar(
    ["Ücretsiz", "Ücretli"],
    [free_games, paid_games],
    color=colors,
    width=0.55
)

axes[1].set_title("Ücretsiz ve Ücretli Oyunlar")
axes[1].set_ylabel("Oyun Sayısı")
axes[1].set_ylim(0, max(free_games, paid_games) * 1.2)

axes[1].bar_label(
    bars,
    padding=5,
    fontsize=12,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig("02_fiyat_dagilimi.png", dpi=300,
            bbox_inches="tight")
plt.show()

# %% [markdown]
# Eğitim veri setindeki oyunların ortalama fiyatı 6,24 USD,
# medyan fiyatı ise 3,83 USD olarak hesaplanmıştır.
# 
# Oyunların %13,70'i ücretsiz, %86,30'u ise ücretlidir.
# Oyunların %75'inin fiyatı 8,99 USD veya altındadır.
# 
# Ortalama fiyatın medyandan yüksek olması ve histogramın
# incelenmesi sonucunda fiyat dağılımının sağa çarpık olduğu
# gözlemlenmiştir.
# 
# Yüksek fiyatlı oyunlar veri setinden çıkarılmamış, fiyat
# dağılımındaki çarpıklığın azaltılması amacıyla öznitelik
# mühendisliği aşamasında logaritmik dönüşüm uygulanmasına
# karar verilmiştir.

# %% [markdown]
# ### 8.4. Fiyat grupları

# %%
# Fiyat gruplarının oluşturulması
price_bins = [-1, 0, 5, 10, 20, 40, np.inf]

price_labels = [
    "Ücretsiz",
    "0-5 $",
    "5-10 $",
    "10-20 $",
    "20-40 $",
    "40+ $"
]

eda_df["Price_group"] = pd.cut(
    eda_df["Price"],
    bins=price_bins,
    labels=price_labels
)

# Fiyat gruplarına göre analiz
price_analysis = eda_df.groupby(
    "Price_group", observed=True
)["iyi_karsilanma"].agg(["count", "mean"])

price_analysis.columns = ["Oyun Sayısı", "Olumlu Oranı"]
price_analysis["Olumlu Oranı"] *= 100

display(price_analysis.round(2))

# Grafik
fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    price_analysis.index.astype(str),
    price_analysis["Olumlu Oranı"],
    color=sns.color_palette("crest", len(price_analysis)),
    width=0.65
)

ax.bar_label(bars, fmt="%.1f%%", padding=4)

ax.axhline(
    y=y_train.mean() * 100,
    color="#E74C3C",
    linestyle="--",
    label="Genel Ortalama"
)

ax.set_title("Fiyat Gruplarına Göre Çok Olumlu Karşılanma")
ax.set_xlabel("Fiyat Aralığı (USD)")
ax.set_ylabel("Çok Olumlu Karşılanan Oyun Oranı (%)")
ax.set_ylim(0, 100)
ax.legend()

plt.tight_layout()
plt.savefig("03_fiyat_basari.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# Fiyat gruplarına göre oyunların çok olumlu karşılanma oranları incelendiğinde, en yüksek oranın %63,1 ile 5-10 dolar aralığındaki oyunlara ait olduğu görülmektedir. Bu grubu %61,6 ile 10-20 dolar aralığındaki oyunlar takip etmektedir.
# 
# Ücretsiz oyunlarda bu oran %47,5 iken 40 dolar ve üzerindeki oyunlarda %43,5 seviyesine düşmektedir. Elde edilen sonuçlar, fiyat arttıkça olumlu karşılanma oranının düzenli olarak artmadığını göstermektedir. Orta fiyat grubundaki oyunların daha yüksek olumlu karşılanma oranlarına sahip olması, fiyat değişkeni ile hedef değişken arasında doğrusal olmayan bir ilişki bulunabileceğini düşündürmektedir.

# %% [markdown]
# ### 8.5. Oyun türleri

# %%
# Oyun türlerinin ayrıştırılması
genre_df = eda_df[["Genres", "iyi_karsilanma"]].dropna().copy()

genre_df["Genres"] = genre_df["Genres"].str.split(",")

genre_df = genre_df.explode("Genres")

genre_df["Genres"] = genre_df["Genres"].str.strip()

# Türlere göre istatistikler
genre_analysis = genre_df.groupby(
    "Genres"
)["iyi_karsilanma"].agg(["count", "mean"])

genre_analysis.columns = ["Oyun Sayısı", "Olumlu Oranı"]
genre_analysis["Olumlu Oranı"] *= 100

# En az 100 oyun bulunan türler
genre_analysis = genre_analysis[
    genre_analysis["Oyun Sayısı"] >= 100
].sort_values("Olumlu Oranı", ascending=False)

display(genre_analysis.round(2))

# Grafik
fig, ax = plt.subplots(figsize=(11, 8))

bars = ax.barh(
    genre_analysis.index,
    genre_analysis["Olumlu Oranı"],
    color=sns.color_palette("viridis", len(genre_analysis))
)

ax.bar_label(bars, fmt="%.1f%%", padding=4)

ax.axvline(
    y_train.mean() * 100,
    color="#E74C3C",
    linestyle="--",
    label="Genel Ortalama"
)

ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_title("Oyun Türlerine Göre Çok Olumlu Karşılanma")
ax.set_xlabel("Çok Olumlu Karşılanan Oyun Oranı (%)")
ax.set_ylabel("Oyun Türü")
ax.legend()

plt.tight_layout()
plt.savefig("04_tur_basari.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# Oyun türlerine göre yapılan incelemede Casual kategorisinin %59,2 ile en yüksek çok olumlu karşılanma oranına sahip olduğu görülmektedir. Adventure (%56,9) ve Indie (%56,7) kategorileri de genel ortalamanın üzerinde yer almaktadır.
# 
# En düşük oran ise %20,1 ile Massively Multiplayer kategorisinde gözlemlenmiştir. Oyun türleri arasında belirgin farklılıkların bulunması, tür bilgisinin kullanıcı değerlendirmelerinin tahmin edilmesinde faydalı bir özellik olabileceğini göstermektedir. Bu nedenle oyun türlerinin modelleme aşamasında değerlendirilmesine karar verilmiştir.

# %% [markdown]
# ### 8.6. Platformlar

# %%
platforms = ["Windows", "Mac", "Linux"]

platform_results = []

for platform in platforms:

    for status in [True, False]:

        group = eda_df[eda_df[platform] == status]

        platform_results.append({
            "Platform": platform,
            "Durum": "Destekliyor" if status else "Desteklemiyor",
            "Oyun Sayısı": len(group),
            "Olumlu Oranı": group["iyi_karsilanma"].mean() * 100
        })

platform_df = pd.DataFrame(platform_results)

display(platform_df.round(2))

# Grafik
fig, ax = plt.subplots(figsize=(10, 6))

sns.barplot(
    data=platform_df,
    x="Platform",
    y="Olumlu Oranı",
    hue="Durum",
    palette=colors,
    errorbar=None,
    ax=ax
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=4)

ax.set_title("Platform Desteği ve Olumlu Karşılanma")
ax.set_ylabel("Çok Olumlu Karşılanan Oyun Oranı (%)")
ax.set_xlabel("Platform")
ax.set_ylim(0, 100)

plt.tight_layout()
plt.savefig("05_platform_basari.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# Mac desteğine sahip oyunların çok olumlu karşılanma oranı %61,9 iken Mac desteği bulunmayan oyunlarda bu oran %53,1 olarak hesaplanmıştır. Benzer şekilde Linux desteğine sahip oyunlarda %63,2, Linux desteği bulunmayan oyunlarda ise %53,8 oranı elde edilmiştir.
# 
# Mac ve Linux desteğine sahip oyunların daha yüksek olumlu karşılanma oranlarına sahip olduğu gözlemlenmiştir. Ancak bu durum platform desteğinin doğrudan kullanıcı memnuniyetini artırdığını kanıtlamamaktadır. Platform desteği değişkenlerinin tahmin performansına katkısı modelleme aşamasında değerlendirilecektir.

# %% [markdown]
# ### 8.7. Dil desteği

# %%
# Desteklenen dil sayısının hesaplanması
def count_languages(value):

    if isinstance(value, list):
        return len(value)

    if pd.isna(value):
        return 0

    try:
        result = ast.literal_eval(value)

        if isinstance(result, list):
            return len(result)

    except (ValueError, SyntaxError):
        pass

    return len([
        item for item in str(value).split(",")
        if item.strip()
    ])


eda_df["Language_count"] = (
    eda_df["Supported languages"].apply(count_languages)
)

# Dil grupları
eda_df["Language_group"] = pd.cut(
    eda_df["Language_count"],
    bins=[-1, 0, 1, 5, 10, 20, np.inf],
    labels=["0", "1", "2-5", "6-10", "11-20", "21+"]
)

language_analysis = eda_df.groupby(
    "Language_group", observed=True
)["iyi_karsilanma"].agg(["count", "mean"])

language_analysis.columns = ["Oyun Sayısı", "Olumlu Oranı"]
language_analysis["Olumlu Oranı"] *= 100

display(language_analysis.round(2))

# Grafik
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    language_analysis.index.astype(str),
    language_analysis["Olumlu Oranı"],
    color=sns.color_palette("crest", len(language_analysis)),
    width=0.65
)

ax.bar_label(bars, fmt="%.1f%%", padding=4)

ax.set_title("Dil Desteği ve Olumlu Karşılanma")
ax.set_xlabel("Desteklenen Dil Sayısı")
ax.set_ylabel("Çok Olumlu Karşılanan Oyun Oranı (%)")
ax.set_ylim(0, 100)

plt.tight_layout()
plt.savefig("06_dil_basari.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# Desteklenen dil sayısına göre yapılan analizde, yalnızca bir dili destekleyen oyunların çok olumlu karşılanma oranı %54,2 olarak hesaplanmıştır. Bu oran 11-20 dil destekleyen oyunlarda %59,9'a, 21 ve üzeri dil destekleyen oyunlarda ise %64,5'e yükselmektedir.
# 
# Dil sayısı sıfır olarak görünen oyunlarda %84,6 gibi yüksek bir oran elde edilmiştir. Ancak bu grubun örneklem büyüklüğü ve olası eksik veri durumları incelenmeden kesin bir değerlendirme yapılması uygun değildir.
# 
# Genel olarak geniş dil desteğine sahip oyunların daha yüksek olumlu karşılanma oranlarına ulaşabildiği gözlemlenmiştir.

# %% [markdown]
# ### 8.8. Çıkış yılı

# %%
# Çıkış yılının elde edilmesi
eda_df["Release_year"] = pd.to_datetime(
    eda_df["Release date"],
    format="mixed",
    errors="coerce"
).dt.year

year_analysis = eda_df.groupby(
    "Release_year"
)["iyi_karsilanma"].agg(["count", "mean"])

year_analysis.columns = ["Oyun Sayısı", "Olumlu Oranı"]
year_analysis["Olumlu Oranı"] *= 100

year_analysis = year_analysis[
    year_analysis["Oyun Sayısı"] >= 50
].copy()

year_analysis.index = year_analysis.index.astype(int)

display(year_analysis.round(2))

# Grafikler
fig, axes = plt.subplots(2, 1, figsize=(13, 10))

# Yıllara göre oyun sayısı
axes[0].bar(
    year_analysis.index,
    year_analysis["Oyun Sayısı"],
    color="#34495E"
)

axes[0].set_title("Çıkış Yıllarına Göre Oyun Sayısı")
axes[0].set_ylabel("Oyun Sayısı")

# Yıllara göre olumlu karşılanma
axes[1].plot(
    year_analysis.index,
    year_analysis["Olumlu Oranı"],
    marker="o",
    linewidth=2.5,
    color="#16A085"
)

axes[1].axhline(
    y_train.mean() * 100,
    color="#E74C3C",
    linestyle="--",
    label="Genel Ortalama"
)

axes[1].set_title("Yıllara Göre Çok Olumlu Karşılanma")
axes[1].set_xlabel("Çıkış Yılı")
axes[1].set_ylabel("Oran (%)")
axes[1].set_ylim(0, 100)
axes[1].legend()

for ax in axes:
    ax.set_xticks(year_analysis.index)
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("07_yillik_analiz.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# Oyunların çıkış yıllarına göre dağılımı incelendiğinde, veri setindeki oyun sayısının özellikle 2014 yılından itibaren önemli ölçüde arttığı görülmektedir. En fazla oyun yaklaşık 2.550 oyun ile 2024 yılında yer almaktadır.
# 
# Çok olumlu karşılanma oranları incelendiğinde ise 2015 yılında yaklaşık %40 seviyesine kadar gerileyen oranın sonraki yıllarda genel olarak yükseldiği ve 2025 yılında yaklaşık %70 seviyesine ulaştığı görülmektedir.
# 
# Yıllara göre gözlemlenen bu değişim, çıkış yılı bilgisinin tahmin sürecinde kullanılabilecek bir özellik olduğunu düşündürmektedir. Bununla birlikte, özellikle 2026 yılına ait gözlem sayısının düşük olması nedeniyle bu yıla ilişkin sonuçlar dikkatli yorumlanmalıdır.

# %% [markdown]
# ### 8.9. Pearson korelasyonları

# %%
# Korelasyon analizinde kullanılacak değişkenler
correlation_columns = [
    "Price",
    "Required age",
    "Achievements",
    "Windows",
    "Mac",
    "Linux",
    "Language_count",
    "Release_year",
    "iyi_karsilanma"
]

corr_df = eda_df[correlation_columns].copy()

# Türkçe sütun isimleri
corr_df.columns = [
    "Fiyat",
    "Yaş Sınırı",
    "Başarım Sayısı",
    "Windows",
    "Mac",
    "Linux",
    "Dil Sayısı",
    "Çıkış Yılı",
    "Olumlu Karşılanma"
]

# Korelasyon matrisinin hesaplanması
correlation_matrix = corr_df.corr(method="pearson")

# Isı haritası
plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    square=True,
    annot_kws={"size": 10}
)

plt.title("Öznitelikler Arasındaki Korelasyon Matrisi", pad=20)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig("08_korelasyon.png", dpi=300, bbox_inches="tight")
plt.show()

# Hedef değişken ile korelasyonlar
print("Hedef değişken ile korelasyonlar:")

display(
    correlation_matrix["Olumlu Karşılanma"]
    .drop("Olumlu Karşılanma")
    .sort_values(ascending=False)
    .round(4)
)

# %% [markdown]
# Korelasyon matrisi incelendiğinde, hedef değişken ile en yüksek pozitif doğrusal ilişkiye sahip özelliğin 0,15 korelasyon katsayısı ile çıkış yılı olduğu görülmektedir. Bu değişkeni Mac desteği (0,08), Linux desteği (0,07) ve fiyat (0,05) takip etmektedir.
# 
# Bağımsız değişkenler arasındaki en yüksek korelasyon ise 0,59 ile Mac ve Linux desteği arasında gözlemlenmiştir. Bu durum, Mac desteğine sahip oyunların Linux desteğine de sahip olma eğiliminde olduğunu göstermektedir.
# 
# Hedef değişken ile incelenen özellikler arasındaki doğrusal ilişkilerin genel olarak zayıf olduğu görülmektedir. Bu nedenle modelleme aşamasında doğrusal ilişkilerin yanı sıra doğrusal olmayan ilişkileri de öğrenebilen makine öğrenmesi algoritmalarının karşılaştırılması uygun görülmüştür.

# %% [markdown]
# ### 8.10. Aykırı değerler
# 
# Fiyat, başarım sayısı ve açıklama uzunluğu için IQR kuralı (Q3 + 1,5 × IQR) yalnızca eğitim kümesine uygulandı.

# %%
aykiri_df = pd.DataFrame({
    "Fiyat (USD)": X_train["Price"],
    "Başarım sayısı": X_train["Achievements"],
    "Açıklama uzunluğu (karakter)": X_train["About the game"].fillna("").astype(str).str.len()
})

q1 = aykiri_df.quantile(0.25)
q3 = aykiri_df.quantile(0.75)
ust_sinirlar = q3 + 1.5 * (q3 - q1)

aykiri_ozet = pd.DataFrame({
    "Medyan": aykiri_df.median(),
    "IQR üst sınırı": ust_sinirlar,
    "%99 değeri": aykiri_df.quantile(0.99),
    "En büyük": aykiri_df.max(),
    "Aykırı sayısı": (aykiri_df > ust_sinirlar).sum(),
    "Aykırı oranı (%)": (aykiri_df > ust_sinirlar).mean() * 100
})
display(aykiri_ozet.round(2))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, sutun in zip(axes, aykiri_df.columns):
    ax.boxplot(np.log1p(aykiri_df[sutun]))
    ax.set_title(sutun)
    ax.set_ylabel("log(1 + değer)")
    ax.set_xticks([])
plt.tight_layout()
plt.savefig("09_aykiri_degerler.png", dpi=300, bbox_inches="tight")
plt.show()

# %% [markdown]
# Grafik, üç değişkende de uzun bir üst kuyruk olup olmadığını logaritmik ölçekte gösterir. Bu değerler gerçek mağaza kayıtları olduğu için hiçbir oyun silinmedi. Fiyat için ayrıca logaritmik dönüşüm kullanıldı; ağaç tabanlı modeller uç değerlerden görece az etkilenir, lojistik regresyonda ise etkileri sınırlılık olarak dikkate alınmalıdır.

# %% [markdown]
# ### 8.11. Bulguların özeti

# %% [markdown]
# Keşifsel veri analizi kapsamında Steam oyunlarına ait sınıf dağılımı, fiyat bilgileri, oyun türleri, platform desteği, desteklenen dil sayısı, çıkış yılları ve öznitelikler arasındaki ilişkiler incelenmiştir.
# 
# Gerçekleştirilen analizler sonucunda aşağıdaki bulgular elde edilmiştir:
# 
# - Hedef değişkenin sınıf dağılımında ciddi bir dengesizlik bulunmamaktadır.
# - Orta fiyat grubundaki oyunların çok olumlu karşılanma oranları daha yüksektir.
# - Oyun türlerine göre olumlu karşılanma oranları farklılık göstermektedir.
# - Mac ve Linux desteğine sahip oyunlarda daha yüksek olumlu karşılanma oranları gözlemlenmiştir.
# - Geniş dil desteğine sahip oyunlarda olumlu karşılanma oranının genel olarak daha yüksek olduğu görülmüştür.
# - Oyunların çıkış yıllarına göre kullanıcı değerlendirmelerinde farklılıklar bulunmaktadır.
# - İncelenen sayısal özellikler ile hedef değişken arasındaki doğrusal ilişkilerin zayıf olduğu belirlenmiştir.
# 
# Elde edilen bulgular, oyunların çok olumlu karşılanma durumunun tahmin edilmesinde birden fazla özelliğin birlikte değerlendirilmesinin uygun olacağını göstermektedir.
# 
# Bir sonraki aşamada özellik mühendisliği işlemleri gerçekleştirilerek veriler makine öğrenmesi algoritmalarının kullanımına uygun hâle getirilecektir. Ardından farklı sınıflandırma algoritmaları kullanılarak modeller oluşturulacak ve performansları karşılaştırılacaktır.

# %% [markdown]
# ## 9. Özellik mühendisliği
# 
# ### 9.1. Nadir gruplar ve dil biçimlerinin kontrolü

# %%
# Eğitim veri setinin mevcut yapısının kontrol edilmesi

print("Eğitim veri setinin boyutu:", X_train.shape)

print("\nMevcut sütunlar:")
print(X_train.columns.tolist())

print("\nVeri tipleri:")
print(X_train.dtypes)

print("\nİlk 5 gözlem:")
display(X_train.head())

# %%
import ast
import pandas as pd

# Orijinal eğitim verisini korumak için kopyalama
kontrol_df = X_train.copy()

# Hedef değişkenin eklenmesi
kontrol_df["Hedef"] = y_train

# Desteklenen dil sayısını hesaplayan fonksiyon
def dil_sayisi_hesapla(deger):
    if isinstance(deger, list):
        return len(deger)

    if pd.isna(deger):
        return pd.NA

    try:
        diller = ast.literal_eval(str(deger))
        if isinstance(diller, list):
            return len(diller)
    except (ValueError, SyntaxError):
        pass

    return pd.NA

kontrol_df["Dil_Sayisi"] = kontrol_df[
    "Supported languages"
].apply(dil_sayisi_hesapla)

# Windows desteğinin incelenmesi
print("=" * 55)
print("WINDOWS DESTEĞİ ANALİZİ")
print("=" * 55)

windows_analiz = kontrol_df.groupby("Windows").agg(
    Oyun_Sayisi=("Hedef", "size"),
    Cok_Olumlu_Sayisi=("Hedef", "sum"),
    Cok_Olumlu_Orani=("Hedef", "mean")
)

windows_analiz["Cok_Olumlu_Orani"] = (
    windows_analiz["Cok_Olumlu_Orani"] * 100
).round(2)

display(windows_analiz)

# Dil desteğinin incelenmesi
print("\n" + "=" * 55)
print("DİL DESTEĞİ ANALİZİ")
print("=" * 55)

sifir_dil = kontrol_df[kontrol_df["Dil_Sayisi"] == 0]

print("Dil sayısı 0 olan oyun sayısı:", len(sifir_dil))

print("Eksik veya okunamayan dil bilgisi:",
      kontrol_df["Dil_Sayisi"].isna().sum())

print("Çok olumlu karşılanan oyun sayısı:",
      sifir_dil["Hedef"].sum())

if len(sifir_dil) > 0:
    print("Çok olumlu karşılanma oranı: %"
          f"{sifir_dil['Hedef'].mean() * 100:.2f}")

# Örnek kayıtların görüntülenmesi
print("\nDil sayısı 0 olan örnek kayıtlar:")

display(sifir_dil[
    ["Supported languages", "Full audio languages",
     "Price", "Windows", "Hedef"]
].head(10))

# %% [markdown]
# **Analiz Sonuçları ve Alınan Kararlar**
# 
# Yapılan inceleme sonucunda eğitim veri setindeki 24.257 oyunun 24.255'inin Windows işletim sistemini desteklediği, yalnızca 2 oyunun Windows desteğine sahip olmadığı belirlenmiştir. Bu değişkenin oldukça düşük varyansa sahip olması nedeniyle model girdilerinden çıkarılmasına karar verilmiştir.
# 
# Desteklenen dil sayısı sıfır olan 13 oyunun 11'inin çok olumlu karşılandığı ve bu grubun %84,62 oranına sahip olduğu görülmüştür. Ancak örneklem büyüklüğünün oldukça küçük olması nedeniyle bu sonuç genellenebilir kabul edilmemiştir.
# 
# Ayrıca 123 kaydın dil bilgisinin eksik veya mevcut yöntemle okunamadığı tespit edilmiştir. Veri kaybının önlenmesi amacıyla bu kayıtların doğrudan silinmemesine ve özellik mühendisliği aşamasında ayrıca değerlendirilmesine karar verilmiştir.

# %% [markdown]
# ### 9.2. Liste biçimleri ve yeni özellikler

# %%
# Okunamayan dil bilgilerinin incelenmesi

okunamayan_diller = kontrol_df[
    kontrol_df["Dil_Sayisi"].isna()
]

print("Toplam okunamayan kayıt sayısı:",
      len(okunamayan_diller))

print("\nGerçek eksik değer (NaN) sayısı:",
      okunamayan_diller["Supported languages"].isna().sum())

print("\nEn sık karşılaşılan değerler:")

display(
    okunamayan_diller["Supported languages"]
    .astype(str)
    .value_counts()
    .head(15)
)

# Kategorik verilerin yapısının incelenmesi

print("\nKategorik sütunların örnek değerleri:")

for sutun in [
    "Supported languages",
    "Full audio languages",
    "Genres",
    "Categories",
    "Developers",
    "Publishers"
]:
    print("\n" + "=" * 50)
    print(sutun)
    print("=" * 50)

    for deger in X_train[sutun].dropna().head(3):
        print(repr(deger))

# %%
import pandas as pd
import numpy as np
import ast
import re

# Liste biçimindeki verileri güvenli şekilde ayrıştırma
def liste_ayristir(deger):

    if isinstance(deger, list):
        return [str(x).strip() for x in deger if str(x).strip()]

    if pd.isna(deger):
        return None

    metin = str(deger).strip()

    if not metin:
        return None

    # Standart liste dönüşümü
    try:
        sonuc = ast.literal_eval(metin)

        if isinstance(sonuc, list):
            return [str(x).strip() for x in sonuc if str(x).strip()]

    except (ValueError, SyntaxError):
        pass

    # Alternatif liste ayrıştırma yöntemi
    if metin.startswith("[") and metin.endswith("]"):

        icerik = metin[1:-1].strip()

        if not icerik:
            return []

        if icerik[0] in ("'", '"') and icerik[-1] in ("'", '"'):

            parcalar = re.split(
                r"""['"]\s*,\s*['"]""",
                icerik[1:-1]
            )

            return [x.strip() for x in parcalar if x.strip()]

        return None

    # Virgülle ayrılmış normal metinler
    return [x.strip() for x in metin.split(",") if x.strip()]


# Liste elemanlarının sayısını hesaplama
def liste_sayisi(deger):

    liste = liste_ayristir(deger)

    if liste is None:
        return np.nan

    return len(liste)


# Yeni yöntemin kontrol edilmesi
yeni_dil_sayisi = X_train["Supported languages"].apply(liste_sayisi)

print("Toplam oyun sayısı:", len(X_train))

print("Okunamayan kayıt sayısı:",
      yeni_dil_sayisi.isna().sum())

print("Dil sayısı 0 olan oyun sayısı:",
      (yeni_dil_sayisi == 0).sum())

print("Maksimum dil sayısı:",
      yeni_dil_sayisi.max())

print("Ortalama dil sayısı:",
      round(yeni_dil_sayisi.mean(), 2))

print("\nÖnceden okunamayan kayıtların yeni sonuçları:")

display(
    yeni_dil_sayisi.loc[okunamayan_diller.index]
    .describe()
)
print("EDA ve model dil sayımları arasındaki fark (satır)", int((eda_df["Language_count"] != yeni_dil_sayisi).sum()))

# %% [markdown]
# İlk yöntem 123 dil listesini okuyamadı. Alternatif ayrıştırma sonrasında okunamayan kayıt kalmadı. 13 oyunda liste boştu. Boş listeyi eksik kayıttan ayrı ele aldık. İlk grafiklerin ve modelin dil sayımları için ayrıca satır bazında karşılaştırma eklendi.

# %%
# Özellik mühendisliği fonksiyonu

def ozellik_muhendisligi(veri):

    df = veri.copy()

    # 1. Çıkış tarihi özellikleri
    tarih = pd.to_datetime(
        df["Release date"],
        format="mixed",
        errors="coerce"
    )

    df["Release_Year"] = tarih.dt.year
    df["Release_Month"] = tarih.dt.month

    # 2. Fiyat özellikleri
    df["Is_Free"] = (df["Price"] == 0).astype(int)

    df["Price_Log"] = np.log1p(df["Price"])

    # 3. Dil desteği özellikleri
    df["Language_Count"] = (
        df["Supported languages"].apply(liste_sayisi)
    )

    df["Audio_Language_Count"] = (
        df["Full audio languages"].apply(liste_sayisi)
    )

    # 4. Web sitesi ve destek bağlantısı
    df["Has_Website"] = (
        df["Website"].fillna("")
        .astype(str).str.strip().ne("").astype(int)
    )

    df["Has_Support"] = (
        df["Support url"].fillna("")
        .astype(str).str.strip().ne("").astype(int)
    )

    # 5. Oyun açıklamasının karakter uzunluğu
    df["Description_Length"] = (
        df["About the game"]
        .fillna("").astype(str).str.len()
    )

    # 6. Oyun türü ve kategori sayıları
    df["Genre_Count"] = (
        df["Genres"].apply(liste_sayisi)
    )

    df["Category_Count"] = (
        df["Categories"].apply(liste_sayisi)
    )

    # 7. Başarım bilgisi
    df["Has_Achievements"] = (
        df["Achievements"] > 0
    ).astype(int)

    # 8. Desteklenen platform sayısı
    df["Platform_Count"] = (
        df[["Windows", "Mac", "Linux"]]
        .astype(int).sum(axis=1)
    )

    # 9. Boolean değişkenlerin sayısallaştırılması
    df["Mac"] = df["Mac"].astype(int)
    df["Linux"] = df["Linux"].astype(int)

    # Düşük varyansa sahip Windows sütununun çıkarılması
    df = df.drop(columns=["Windows"])

    return df


# Eğitim verisine özellik mühendisliği uygulanması
X_train_fe = ozellik_muhendisligi(X_train)

# Boyut kontrolü
print("Özellik mühendisliği öncesi:", X_train.shape)
print("Özellik mühendisliği sonrası:", X_train_fe.shape)

print("\nYeni oluşturulan özellikler:")

yeni_ozellikler = [
    sutun for sutun in X_train_fe.columns
    if sutun not in X_train.columns
]

for i, ozellik in enumerate(yeni_ozellikler, 1):
    print(f"{i}. {ozellik}")

print("\nToplam yeni özellik sayısı:", len(yeni_ozellikler))

# %%
# Yeni özelliklerin istatistiksel incelemesi

print("YENİ ÖZELLİKLERİN İSTATİSTİKSEL ÖZETİ")
print("=" * 60)

display(
    X_train_fe[yeni_ozellikler]
    .describe().T.round(2)
)

print("\nEKSİK DEĞER KONTROLÜ")
print("=" * 60)

display(
    X_train_fe[yeni_ozellikler]
    .isnull().sum()
    .to_frame("Eksik Değer Sayısı")
)

print("\nİLK 5 GÖZLEM")
print("=" * 60)

display(X_train_fe[yeni_ozellikler].head())

# Önceden okunamayan dil listelerinden örnekler
print("\nDİL AYRIŞTIRMA KONTROLÜ")

for deger in okunamayan_diller["Supported languages"].head(3):
    diller = liste_ayristir(deger)
    print("Dil sayısı:", len(diller))
    print("İlk 3 dil:", diller[:3])
    print("Son 3 dil:", diller[-3:])
    print("-" * 40)

# %% [markdown]
# ### 9.3. Çoklu kategoriler
# 
# Türler ve kategoriler birden fazla değer taşıyor. Her etiketi ayrı bir ikili sütunla temsil ettik. Firma adlarındaki virgüller isimleri parçalayabildiğinden geliştirici ve yayıncı frekansları yaklaşık değerlerdir. Bu iki alanı modelden çıkardık.

# %%
# Kategorik değişkenlerin incelenmesi

from collections import Counter

kategorik_sutunlar = [
    "Genres",
    "Categories",
    "Developers",
    "Publishers"
]

kategorik_ozet = []

for sutun in kategorik_sutunlar:

    ayrilmis = X_train_fe[sutun].apply(liste_ayristir)

    tum_degerler = [
        eleman
        for liste in ayrilmis
        if liste is not None
        for eleman in liste
    ]

    sayac = Counter(tum_degerler)

    kategorik_ozet.append({
        "Değişken": sutun,
        "Benzersiz Değer": len(sayac),
        "Eksik Değer": ayrilmis.isna().sum(),
        "Boş Liste": ayrilmis.apply(
            lambda x: isinstance(x, list) and len(x) == 0
        ).sum()
    })

    print("=" * 60)
    print(f"{sutun} - En Sık Görülen 10 Değer")
    print("=" * 60)

    display(
        pd.DataFrame(
            sayac.most_common(10),
            columns=["Değer", "Frekans"]
        )
    )

# Genel özet tablosu
print("\nKATEGORİK DEĞİŞKENLERİN GENEL ÖZETİ")

kategorik_ozet_df = pd.DataFrame(kategorik_ozet)

display(kategorik_ozet_df)

# %% [markdown]
# ### 9.4. Model girdileri

# %%
# Sayısal özellikler

sayisal_ozellikler = [
    "Required age",
    "Price",
    "Achievements",
    "Release_Year",
    "Release_Month",
    "Price_Log",
    "Language_Count",
    "Audio_Language_Count",
    "Description_Length",
    "Genre_Count",
    "Category_Count",
    "Platform_Count"
]

# İkili (Binary) özellikler

ikili_ozellikler = [
    "Mac",
    "Linux",
    "Is_Free",
    "Has_Website",
    "Has_Support",
    "Has_Achievements"
]

# Çoklu kategorik özellikler

kategorik_ozellikler = [
    "Genres",
    "Categories"
]

# Tüm model girdilerinin birleştirilmesi

model_ozellikleri = (
    sayisal_ozellikler +
    ikili_ozellikler +
    kategorik_ozellikler
)

# Model eğitiminde kullanılacak veri seti

X_train_model = X_train_fe[model_ozellikleri].copy()

# Kullanılmayan sütunların belirlenmesi

kullanilmayan_sutunlar = [
    sutun for sutun in X_train_fe.columns
    if sutun not in model_ozellikleri
]

print("=" * 55)
print("MODEL GİRDİLERİ")
print("=" * 55)

print("Sayısal özellik sayısı:", len(sayisal_ozellikler))
print("İkili özellik sayısı:", len(ikili_ozellikler))
print("Kategorik özellik sayısı:", len(kategorik_ozellikler))
print("Toplam özellik sayısı:", len(model_ozellikleri))

print("\nModel veri setinin boyutu:", X_train_model.shape)

print("\nModel dışında bırakılan sütunlar:")

for sutun in kullanilmayan_sutunlar:
    print("-", sutun)

print("\nModel girdilerinin ilk 5 satırı:")

display(X_train_model.head())

# %% [markdown]
# ### 9.5. Bütünlük kontrolleri

# %%
# Özellik mühendisliği sonrası son kontroller

import numpy as np
import pandas as pd

print("=" * 60)
print("VERİ SETİ SON KONTROLLERİ")
print("=" * 60)

# 1. Boyut kontrolü
print("\n1. BOYUT KONTROLÜ")

print("Eğitim verisi:", X_train_model.shape)
print("Hedef değişken:", y_train.shape)
print("Test verisi:", X_test.shape)

print("Satır sayıları uyumlu:",
      len(X_train_model) == len(y_train))

print("İndeksler uyumlu:",
      X_train_model.index.equals(y_train.index))


# 2. Eksik değer kontrolü
print("\n2. EKSİK DEĞER KONTROLÜ")

eksik_kontrol = pd.DataFrame({
    "Eksik Sayısı": X_train_model.isnull().sum(),
    "Eksik Oranı (%)": (
        X_train_model.isnull().mean() * 100
    ).round(2)
})

display(
    eksik_kontrol[eksik_kontrol["Eksik Sayısı"] > 0]
)

print("Hedef değişkendeki eksik değer:",
      y_train.isnull().sum())


# 3. Sonsuz değer kontrolü
print("\n3. SONSUZ DEĞER KONTROLÜ")

sayisal_veri = X_train_model[
    sayisal_ozellikler + ikili_ozellikler
]

print("Sonsuz değer sayısı:",
      np.isinf(sayisal_veri).sum().sum())


# 4. Tekrarlanan sütun kontrolü
print("\n4. TEKRARLANAN SÜTUN KONTROLÜ")

print("Tekrarlanan sütun sayısı:",
      X_train_model.columns.duplicated().sum())


# 5. Sabit özellik kontrolü
print("\n5. SABİT ÖZELLİK KONTROLÜ")

sabit_ozellikler = [
    sutun for sutun in sayisal_veri.columns
    if sayisal_veri[sutun].nunique() <= 1
]

print("Sabit özellikler:", sabit_ozellikler)


# 6. İkili değişken kontrolü
print("\n6. İKİLİ DEĞİŞKEN KONTROLÜ")

for sutun in ikili_ozellikler:

    degerler = X_train_model[sutun].unique()

    gecerli = X_train_model[sutun].isin([0, 1]).all()

    print(f"{sutun}: {degerler} | Geçerli: {gecerli}")


# 7. Veri sızıntısı kontrolü
print("\n7. VERİ SIZINTISI KONTROLÜ")

yasakli_sutunlar = [
    "Positive",
    "Negative",
    "Total reviews",
    "Positive ratio", "Positive_ratio", "Total_reviews", "iyi_karsilanma",
    "Hedef",
    "Target",
    "Olumlu_Karsilanma"
]

sizinti_sutunlari = [
    sutun for sutun in X_train_model.columns
    if sutun.lower() in [
        x.lower() for x in yasakli_sutunlar
    ]
]

print("Tespit edilen riskli sütunlar:",
      sizinti_sutunlari)


# 8. Eğitim ve test kümesi kontrolü
print("\n8. EĞİTİM VE TEST AYRIMI")

ortak_indeks = X_train_model.index.intersection(
    X_test.index
)

print("Ortak indeks sayısı:", len(ortak_indeks))


# 9. Hedef değişken dağılımı
print("\n9. HEDEF DEĞİŞKEN DAĞILIMI")

sinif_ozet = pd.DataFrame({
    "Oyun Sayısı": y_train.value_counts(),
    "Oran (%)": (
        y_train.value_counts(normalize=True) * 100
    ).round(2)
})

display(sinif_ozet)

print("\n" + "=" * 60)
print("KONTROLLER TAMAMLANDI")
print("=" * 60)

# %% [markdown]
# 13 özellik üretildi ve Windows sütunu çıkarıldı. Platform sayısı Windows bilgisini dolaylı olarak koruyor. 28 sütundan seçilen 20 girdide tür ve tür sayısı için 64, kategori ve kategori sayısı için 141 eksik değer bulundu.

# %% [markdown]
# ## 10. Ön işleme hattı
# 
# ### 10.1. Dönüşümlerin tanımlanması
# 
# Sayısal eksikler kat içi medyanla dolduruldu. Ölçekleme, lojistik regresyonda farklı birimlerin etkisini dengeliyor. İkili sütunlar korunuyor. Tür ve kategori sözlükleri her eğitim katında yeniden öğreniliyor [2].

# %%
# Gerekli kütüphanelerin yüklenmesi

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import FunctionTransformer

# Sayısal değişkenler için Pipeline

sayisal_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Kategorik eksik değerlerin düzenlenmesi
def kategorik_hazirla(X):
    return X.fillna("Bilinmiyor").astype(str)

# Çoklu kategorik değerlerin ayrıştırılması
def kategori_ayristir(metin):

    liste = liste_ayristir(metin)

    if not liste:
        return ["Bilinmiyor"]

    return liste

# Multi-Hot Encoding Pipeline
def kategorik_pipeline_olustur():

    return Pipeline(steps=[

        ("eksik_deger", FunctionTransformer(
            kategorik_hazirla,
            validate=False
        )),

        ("multi_hot", CountVectorizer(
            analyzer=kategori_ayristir,
            binary=True
        ))

    ])

# Bütün dönüşümlerin birleştirilmesi

on_isleme = ColumnTransformer(
    transformers=[

        ("sayisal",
         sayisal_pipeline,
         sayisal_ozellikler),

        ("ikili",
         "passthrough",
         ikili_ozellikler),

        ("turler",
         kategorik_pipeline_olustur(),
         "Genres"),

        ("kategoriler",
         kategorik_pipeline_olustur(),
         "Categories")

    ],

    remainder="drop"
)

print("Ön işleme Pipeline başarıyla oluşturuldu.")

# %%
# Pipeline yapısının görselleştirilmesi

from sklearn import set_config
from IPython.display import display

set_config(display="diagram")

display(on_isleme)

# %% [markdown]
# ### 10.2. Dönüşüm kontrolü

# %%
from sklearn.base import clone
from scipy import sparse

# Kontrol amacıyla Pipeline kopyası
kontrol_pipeline = clone(on_isleme)

# Yalnızca eğitim verisi üzerinde dönüşüm
X_train_kontrol = kontrol_pipeline.fit_transform(
    X_train_model
)

print("=" * 55)
print("PIPELINE KONTROL SONUÇLARI")
print("=" * 55)

print("Dönüşüm öncesi boyut:",
      X_train_model.shape)

print("Dönüşüm sonrası boyut:",
      X_train_kontrol.shape)

print("Veri yapısı:",
      type(X_train_kontrol).__name__)

# Eksik ve sonsuz değer kontrolü

if sparse.issparse(X_train_kontrol):
    kontrol_verisi = X_train_kontrol.data
else:
    kontrol_verisi = X_train_kontrol

print("Eksik değer sayısı:",
      np.isnan(kontrol_verisi).sum())

print("Sonsuz değer sayısı:",
      np.isinf(kontrol_verisi).sum())

# Oluşturulan kategorik özellik sayıları

tur_sayisi = len(
    kontrol_pipeline
    .named_transformers_["turler"]
    .named_steps["multi_hot"]
    .get_feature_names_out()
)

kategori_sayisi = len(
    kontrol_pipeline
    .named_transformers_["kategoriler"]
    .named_steps["multi_hot"]
    .get_feature_names_out()
)

print("\nÖZELLİK DAĞILIMI")

print("Sayısal özellik:", len(sayisal_ozellikler))
print("İkili özellik:", len(ikili_ozellikler))
print("Oyun türü özelliği:", tur_sayisi)
print("Kategori özelliği:", kategori_sayisi)

print("\nToplam özellik sayısı:",
      X_train_kontrol.shape[1])

# %% [markdown]
# Kontrol dönüşümünde 12 sayısal, 6 ikili, 29 tür ve 66 kategori sütunu elde edildi. Deneme matrisi 24.257 × 113 boyutundaydı. Çapraz doğrulama ham model girdilerinden başlıyor ve bu matrisi kullanmıyor.

# %% [markdown]
# ## 11. Başlangıç modelleri
# 
# ### 11.1. Değerlendirme tasarımı
# 
# Aynı beş tabakalı kat ve 42 rastgelelik tohumu kullanıldı. İki sınıfa eşit ağırlık vermek için ana ölçüt Macro F1 seçildi. Precision, Recall ve F1 pozitif sınıfı özetliyor. ROC-AUC sıralama başarısını ölçüyor. Son tabloda kat ortalamaları ve örnek standart sapmaları veriliyor.

# %%
# Model eğitiminde kullanılacak kütüphaneler

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    make_scorer
)

import time

# Tekrarlanabilirlik için sabit değer
RANDOM_STATE = 42

# 5 katlı tabakalı çapraz doğrulama
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Performans değerlendirme metrikleri
metrikler = {
    "Accuracy": "accuracy",

    "Precision": make_scorer(
        precision_score,
        zero_division=0
    ),

    "Recall": make_scorer(
        recall_score,
        zero_division=0
    ),

    "F1": make_scorer(
        f1_score,
        zero_division=0
    ),

    "Macro_F1": "f1_macro",

    "ROC_AUC": "roc_auc"
}

print("Model eğitim ayarları hazırlandı.")
print("Çapraz doğrulama kat sayısı:", cv.get_n_splits())
print("Random State:", RANDOM_STATE)
print("Ana değerlendirme metriği: Macro F1-Score")

print("\nKullanılacak metrikler:")

for metrik in metrikler:
    print("-", metrik)

# %%
# Stratified K-Fold dağılımının incelenmesi

kat_sonuclari = []

for kat, (train_idx, val_idx) in enumerate(
    cv.split(X_train_model, y_train),
    start=1
):

    y_egitim = y_train.iloc[train_idx]
    y_dogrulama = y_train.iloc[val_idx]

    kat_sonuclari.append({

        "Kat": kat,

        "Eğitim Sayısı": len(train_idx),

        "Doğrulama Sayısı": len(val_idx),

        "Eğitim Sınıf 1 (%)":
            round(y_egitim.mean() * 100, 2),

        "Doğrulama Sınıf 1 (%)":
            round(y_dogrulama.mean() * 100, 2),

        "Ortak Gözlem":
            len(set(train_idx) & set(val_idx))
    })

kat_ozet = pd.DataFrame(kat_sonuclari)

print("5 KATLI ÇAPRAZ DOĞRULAMA DAĞILIMI")
print("=" * 60)

display(kat_ozet)

# %%
# Model sonuçlarının saklanacağı sözlük
model_sonuclari = {}

# Her modelin kat bazlı sonuçları
kat_sonuclari_dict = {}


# Ortak model değerlendirme fonksiyonu

def model_degerlendir(model_adi, model):

    # Ön işleme ve modelin birleştirilmesi
    model_pipeline = Pipeline(steps=[
        ("on_isleme", clone(on_isleme)),
        ("model", clone(model))
    ])

    print("=" * 60)
    print(f"{model_adi} - MODEL EĞİTİMİ")
    print("=" * 60)

    baslangic = time.perf_counter()

    # 5 katlı çapraz doğrulama
    sonuclar = cross_validate(
        estimator=model_pipeline,
        X=X_train_model,
        y=y_train,
        cv=cv,
        scoring=metrikler,
        n_jobs=-1,
        error_score="raise"
    )

    sure = time.perf_counter() - baslangic

    # Kat bazlı sonuçlar
    kat_df = pd.DataFrame({
        metrik: sonuclar[f"test_{metrik}"]
        for metrik in metrikler
    })

    kat_df.index = [
        f"Kat {i}" for i in range(1, len(kat_df) + 1)
    ]

    kat_sonuclari_dict[model_adi] = kat_df.copy()

    print("\nKat Bazlı Performans Sonuçları")
    display(kat_df.round(4))

    # Ortalama ve standart sapma
    ozet = pd.DataFrame({
        "Ortalama": kat_df.mean(),
        "Standart Sapma": kat_df.std(ddof=1)
    })

    print("\nGenel Performans Sonuçları")
    display(ozet.round(4))

    # Sonuçların kaydedilmesi
    model_sonuclari[model_adi] = {
        **kat_df.mean().to_dict(),
        "Macro_F1_Std": kat_df["Macro_F1"].std(ddof=1),
        "Sure_sn": round(sure, 2)
    }

    print(f"\nToplam çalışma süresi: {sure:.2f} saniye")

    print(
        f"Ortalama Macro F1-Score: "
        f"{kat_df['Macro_F1'].mean():.4f}"
    )

    return ozet

# %% [markdown]
# ### 11.2. Çoğunluk sınıfı

# %%
# Dummy Classifier modelinin oluşturulması

dummy_model = DummyClassifier(
    strategy="most_frequent",
    random_state=RANDOM_STATE
)

# Modelin değerlendirilmesi

dummy_sonuc = model_degerlendir(
    "Dummy Classifier",
    dummy_model
)

# %% [markdown]
# Çoğunluk modeli bütün oyunları pozitif sınıfa atadı. %100 duyarlılığa karşın negatif sınıfı hiç yakalayamadı. Macro F1 %35,71 ve ROC-AUC 0,50 oldu.

# %% [markdown]
# ### 11.3. Lojistik regresyon

# %%
# Logistic Regression modelinin oluşturulması

logistic_model = LogisticRegression(
    C=1.0,
    max_iter=2000,
    solver="lbfgs",
    class_weight=None,
    random_state=RANDOM_STATE
)

# Modelin değerlendirilmesi

logistic_sonuc = model_degerlendir(
    "Logistic Regression",
    logistic_model
)

# %% [markdown]
# **Logistic Regression Sonuçlarının Değerlendirilmesi**
# 
# Lojistik Regresyon modeli, 5 katlı tabakalı çapraz doğrulama yöntemiyle değerlendirilmiştir. Modelin ortalama doğruluk oranı %65,45, Precision değeri %66,17, Recall değeri %77,32 ve F1-Score değeri %71,31 olarak hesaplanmıştır.
# 
# Çalışmanın temel değerlendirme metriği olan Macro F1-Score değeri %63,94, ROC-AUC değeri ise 0,7005 olarak elde edilmiştir.
# 
# Referans model ile karşılaştırıldığında doğruluk oranında 9,91 yüzde puan, Macro F1-Score değerinde 28,24 yüzde puan ve ROC-AUC değerinde 20,05 yüzde puan artış sağlanmıştır.
# 
# Referans modele kıyasla Recall değerinde düşüş gözlemlenmiştir. Bunun nedeni, Dummy Classifier modelinin bütün gözlemleri pozitif sınıfa ataması, Lojistik Regresyon modelinin ise her iki sınıf için tahmin gerçekleştirmesidir.
# 
# Macro F1-Score değerinin standart sapmasının 0,0028 olması, modelin farklı çapraz doğrulama alt kümelerinde tutarlı performans sergilediğini göstermektedir.
# 
# Modelin toplam çalışma süresi 12,69 saniye olarak ölçülmüştür. Elde edilen sonuçlar, oluşturulan özelliklerin oyunların olumlu karşılanma durumunun tahmin edilmesinde faydalı bilgiler içerdiğini göstermektedir.

# %%
# Dummy Classifier ve Logistic Regression karşılaştırması

karsilastirma_lr = pd.DataFrame({

    "Dummy Classifier":
        dummy_sonuc["Ortalama"],

    "Logistic Regression":
        logistic_sonuc["Ortalama"]

})

# Performans farkının hesaplanması

karsilastirma_lr["Fark (Yüzde Puan)"] = (
    karsilastirma_lr["Logistic Regression"] -
    karsilastirma_lr["Dummy Classifier"]
) * 100

print("=" * 60)
print("DUMMY CLASSIFIER - LOGISTIC REGRESSION KARŞILAŞTIRMASI")
print("=" * 60)

display(karsilastirma_lr.round(4))

# Macro F1 performans farkı

macro_f1_fark = karsilastirma_lr.loc[
    "Macro_F1", "Fark (Yüzde Puan)"
]

print(
    f"\nMacro F1-Score farkı: "
    f"{macro_f1_fark:+.2f} yüzde puan"
)

# %% [markdown]
# ### 11.4. Karar ağacı

# %%
# Decision Tree modelinin oluşturulması

tree_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=RANDOM_STATE
)

# Modelin değerlendirilmesi

tree_sonuc = model_degerlendir(
    "Decision Tree",
    tree_model
)

# %%
# Eğitilen modellerin karşılaştırılması

karsilastirma_tree = pd.DataFrame(
    model_sonuclari
).T

# Macro F1 değerine göre sıralama

karsilastirma_tree = karsilastirma_tree.sort_values(
    by="Macro_F1",
    ascending=False
)

print("=" * 70)
print("MODEL PERFORMANSLARININ KARŞILAŞTIRILMASI")
print("=" * 70)

display(
    karsilastirma_tree.round(4)
)

# En başarılı modelin belirlenmesi

en_iyi_model = karsilastirma_tree.index[0]

en_iyi_skor = karsilastirma_tree.iloc[0]["Macro_F1"]

print("\nEn yüksek Macro F1 değerine sahip model:",
      en_iyi_model)

print(f"Macro F1-Score: {en_iyi_skor:.4f}")

# Logistic Regression ile performans farkı

tree_fark = (
    model_sonuclari["Decision Tree"]["Macro_F1"] -
    model_sonuclari["Logistic Regression"]["Macro_F1"]
) * 100

print(
    f"\nDecision Tree - Logistic Regression "
    f"Macro F1 farkı: {tree_fark:+.2f} yüzde puan"
)

# %% [markdown]
# Karar ağacının %62,69 Macro F1 değeri lojistik regresyonun yaklaşık 1,26 yüzde puan gerisinde kaldı.

# %% [markdown]
# ### 11.5. Rastgele orman

# %%
# Random Forest modelinin oluşturulması

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    random_state=RANDOM_STATE,
    n_jobs=1
)

# Modelin değerlendirilmesi

rf_sonuc = model_degerlendir(
    "Random Forest",
    rf_model
)

# %%
# Tüm başlangıç modellerinin karşılaştırılması

ilk_model_sonuclari = pd.DataFrame(
    model_sonuclari
).T

# Macro F1 değerine göre sıralama

ilk_model_sonuclari = ilk_model_sonuclari.sort_values(
    by="Macro_F1",
    ascending=False
)

print("=" * 75)
print("BAŞLANGIÇ MODELLERİNİN PERFORMANS KARŞILAŞTIRMASI")
print("=" * 75)

display(ilk_model_sonuclari.round(4))

# En başarılı model

en_iyi_model = ilk_model_sonuclari.index[0]

en_iyi_skor = ilk_model_sonuclari.iloc[0]["Macro_F1"]

print("\nEn başarılı model:", en_iyi_model)

print(f"En yüksek Macro F1-Score: {en_iyi_skor:.4f}")

# Referans modele göre performans artışı

referans_skor = model_sonuclari[
    "Dummy Classifier"
]["Macro_F1"]

print("\nReferans Modele Göre Macro F1 Farkları")
print("-" * 50)

for model_adi, sonuc in ilk_model_sonuclari.iterrows():

    fark = (
        sonuc["Macro_F1"] - referans_skor
    ) * 100

    print(f"{model_adi}: {fark:+.2f} yüzde puan")

# %%
# Başlangıç modellerinin sonuçlarını kaydetme

ilk_model_sonuclari.to_csv(
    "ZeroX_Baslangic_Model_Sonuclari.csv",
    encoding="utf-8-sig"
)

# Kat bazlı sonuçların kaydedilmesi

tum_kat_sonuclari = pd.concat(
    kat_sonuclari_dict,
    names=["Model", "Kat"]
)

tum_kat_sonuclari.to_csv(
    "ZeroX_Capraz_Dogrulama_Sonuclari.csv",
    encoding="utf-8-sig"
)

print("Model sonuçları başarıyla kaydedildi.")

# %% [markdown]
# ## 12. Başlangıç modellerinin karşılaştırılması
# 
# ### 12.1. Altı performans metriği

# %%
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 110,
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "axes.titleweight": "bold"
})

# Modellere özel renkler

model_renkleri = {
    "Dummy Classifier": "#94A3B8",
    "Logistic Regression": "#457B9D",
    "Decision Tree": "#E9A23B",
    "Random Forest": "#2A9D8F"
}

# Grafiklerde kullanılacak veri

grafik_df = ilk_model_sonuclari.copy()

grafik_df = grafik_df.sort_values(
    "Macro_F1",
    ascending=False
)

renkler = [
    model_renkleri[model]
    for model in grafik_df.index
]

print("Grafik ayarları başarıyla oluşturuldu.")

# %%
metrik_listesi = [
    "Accuracy", "Precision", "Recall",
    "F1", "Macro_F1", "ROC_AUC"
]

metrik_isimleri = [
    "Accuracy", "Precision", "Recall",
    "F1-Score", "Macro F1", "ROC-AUC"
]

x = np.arange(len(metrik_listesi))
genislik = 0.19

fig, ax = plt.subplots(figsize=(15, 7))

for i, model in enumerate(grafik_df.index):

    degerler = grafik_df.loc[
        model, metrik_listesi
    ].values * 100

    bars = ax.bar(
        x + (i - 1.5) * genislik,
        degerler,
        width=genislik,
        label=model,
        color=model_renkleri[model],
        edgecolor="white"
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3,
        fontsize=8
    )

ax.set_title(
    "Sınıflandırma Modellerinin Performans Karşılaştırması",
    pad=20
)

ax.set_ylabel("Performans (%)")
ax.set_xlabel("Değerlendirme Metrikleri")

ax.set_xticks(x)
ax.set_xticklabels(metrik_isimleri)

ax.set_ylim(0, 112)
ax.set_yticks(np.arange(0, 101, 10))

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=4
)

ax.grid(axis="x", visible=False)
sns.despine()

plt.tight_layout()

plt.savefig(
    "12_1_Model_Performans_Karsilastirma.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# Modellerin performans metrikleri karşılaştırıldığında Random Forest algoritmasının Accuracy, Precision, F1-Score, Macro F1-Score ve ROC-AUC metriklerinde en yüksek performansı gösterdiği görülmektedir.
# 
# Random Forest modeli %68,07 doğruluk oranına ulaşırken, Logistic Regression %65,45, Decision Tree %63,73 ve Dummy Classifier %55,54 doğruluk oranı elde etmiştir.
# 
# Dummy Classifier modelinin Recall değerinin %100 olmasının nedeni bütün gözlemleri pozitif sınıfa atamasıdır. Bu durum, sınıflandırma modellerinin değerlendirilmesinde tek bir performans metriğinin yeterli olmayabileceğini göstermektedir.
# 
# Genel olarak Random Forest algoritmasının incelenen performans metriklerinin büyük bölümünde diğer modellerden daha başarılı olduğu gözlemlenmiştir.

# %% [markdown]
# ### 12.2. Macro F1 ve katlar arası değişkenlik

# %%
fig, ax = plt.subplots(figsize=(11, 6))

skorlar = grafik_df["Macro_F1"] * 100
sapmalar = grafik_df["Macro_F1_Std"] * 100

bars = ax.bar(
    grafik_df.index,
    skorlar,
    yerr=sapmalar,
    capsize=7,
    color=renkler,
    width=0.60,
    edgecolor="white",
    error_kw={
        "elinewidth": 1.5,
        "ecolor": "#263238"
    }
)

for bar, skor, std in zip(bars, skorlar, sapmalar):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + std + 1.5,
        f"%{skor:.2f} ± {std:.2f}",
        ha="center",
        fontsize=10,
        fontweight="bold"
    )

ax.set_title(
    "Modellerin Macro F1-Score ve Standart Sapma Değerleri",
    pad=18
)

ax.set_ylabel("Macro F1-Score (%)")
ax.set_xlabel("Makine Öğrenmesi Modelleri")

ax.set_ylim(0, 85)

ax.grid(axis="x", visible=False)
sns.despine()

plt.tight_layout()

plt.savefig(
    "12_2_Macro_F1_Standart_Sapma.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# Çalışmanın temel değerlendirme metriği olan Macro F1-Score açısından en yüksek performans %66,57 ile Random Forest algoritması tarafından elde edilmiştir. Bu modeli %63,94 ile Logistic Regression ve %62,69 ile Decision Tree algoritmaları takip etmektedir.
# 
# Referans model olan Dummy Classifier ise %35,71 Macro F1-Score değerine ulaşmıştır. Random Forest modeli, referans modele kıyasla 30,86 yüzde puanlık performans artışı sağlamıştır.
# 
# Standart sapma değerleri incelendiğinde Logistic Regression modelinin 0,28 yüzde puan, Random Forest modelinin 0,34 yüzde puan ve Decision Tree modelinin 0,84 yüzde puan standart sapmaya sahip olduğu görülmektedir.
# 
# Random Forest modelinin yüksek ortalama performans ile düşük katlar arası değişkenliği birlikte sağlaması, model seçiminde önemli bir avantaj olarak değerlendirilmiştir.

# %% [markdown]
# ### 12.3. Performans matrisi

# %%
heatmap_df = grafik_df[metrik_listesi].copy()

heatmap_df.columns = metrik_isimleri

plt.figure(figsize=(12, 5))

sns.heatmap(
    heatmap_df * 100,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    linewidths=1.5,
    linecolor="white",
    vmin=0,
    vmax=100,
    annot_kws={
        "size": 11,
        "weight": "bold"
    },
    cbar_kws={
        "label": "Performans (%)"
    }
)

plt.title(
    "Model Performans Metriklerinin Isı Haritası",
    pad=20
)

plt.xlabel("Performans Metrikleri")
plt.ylabel("Modeller")

plt.xticks(rotation=0)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "12_3_Model_Heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# Isı haritası incelendiğinde Random Forest algoritmasının performans metriklerinin genelinde yüksek değerlere sahip olduğu görülmektedir. Özellikle %74,41 ROC-AUC ve %66,57 Macro F1-Score değerleri ile diğer modellerden ayrışmaktadır.
# 
# Logistic Regression modeli, Decision Tree algoritmasına göre bütün performans metriklerinde daha yüksek sonuçlar elde etmiştir. Bu durum, daha karmaşık model yapılarının her veri setinde daha yüksek performans sağlamayabileceğini göstermektedir.
# 
# Dummy Classifier modelinin Recall değerinin yüksek olmasına rağmen Macro F1-Score ve ROC-AUC değerlerinin düşük kalması, modelin iki sınıfı ayırt etme konusunda yetersiz olduğunu ortaya koymaktadır.
# 
# Elde edilen sonuçlar, model performansının birden fazla değerlendirme metriği kullanılarak incelenmesinin önemini göstermektedir.

# %% [markdown]
# ### 12.4. Çalışma süresi

# %%
sure_df = grafik_df.sort_values(
    "Sure_sn",
    ascending=True
)

sure_renkleri = [
    model_renkleri[model]
    for model in sure_df.index
]

fig, ax = plt.subplots(figsize=(11, 5))

bars = ax.barh(
    sure_df.index,
    sure_df["Sure_sn"],
    color=sure_renkleri,
    height=0.55
)

for bar in bars:

    genislik = bar.get_width()

    ax.text(
        genislik + 2,
        bar.get_y() + bar.get_height() / 2,
        f"{genislik:.2f} sn",
        va="center",
        fontsize=11,
        fontweight="bold"
    )

ax.set_title(
    "Modellerin Toplam Çalışma Süreleri",
    pad=18
)

ax.set_xlabel("Çalışma Süresi (Saniye)")
ax.set_ylabel("Modeller")

ax.set_xlim(
    0,
    sure_df["Sure_sn"].max() * 1.20
)

ax.grid(axis="y", visible=False)
sns.despine()

plt.tight_layout()

plt.savefig(
    "12_4_Calisma_Sureleri.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# Modellerin toplam çalışma süreleri incelendiğinde en kısa sürenin 12,52 saniye ile Decision Tree algoritmasına ait olduğu görülmektedir. Bu modeli 12,69 saniye ile Logistic Regression ve 13,27 saniye ile Dummy Classifier takip etmektedir. Üç süre birbirine çok yakındır.
# 
# Random Forest algoritması ise 148,08 saniyelik çalışma süresiyle en yüksek hesaplama maliyetine sahip model olmuştur. Bunun temel nedenlerinden biri, algoritmanın birden fazla karar ağacının eğitilmesine dayanmasıdır.
# 
# Random Forest modeli, Logistic Regression modeline kıyasla yaklaşık 11,67 kat daha uzun çalışma süresine sahip olmasına rağmen Macro F1-Score açısından 2,63 yüzde puanlık performans artışı sağlamıştır.
# 
# Bu sonuçlar doğrultusunda, yüksek sınıflandırma performansının öncelikli olduğu durumlarda Random Forest algoritmasının, hesaplama kaynaklarının sınırlı olduğu durumlarda ise Logistic Regression algoritmasının tercih edilebileceği değerlendirilmiştir.
# 
# Çalışma sürelerinin kullanılan donanım ve çalışma ortamına bağlı olarak değişebileceği dikkate alınmalıdır.

# %% [markdown]
# ### 12.5. Başlangıç modellerinin değerlendirilmesi
# 
# Bu çalışmada dört farklı sınıflandırma algoritması aynı eğitim veri seti, veri ön işleme yöntemleri ve çapraz doğrulama koşulları altında değerlendirilmiştir.
# 
# Elde edilen sonuçlar doğrultusunda modellerin Macro F1-Score değerlerine göre başarı sıralaması aşağıdaki gibidir:
# 
# 1. Random Forest: %66,57
# 2. Logistic Regression: %63,94
# 3. Decision Tree: %62,69
# 4. Dummy Classifier: %35,71
# 
# Gerçekleştirilen karşılaştırmalar sonucunda Random Forest algoritması en yüksek doğruluk, Macro F1-Score ve ROC-AUC değerlerine ulaşmıştır.
# 
# Logistic Regression algoritması düşük hesaplama maliyeti ve tutarlı performansıyla dikkat çekerken Decision Tree algoritması başlangıç parametreleriyle daha düşük sınıflandırma performansı göstermiştir.
# 
# Random Forest algoritmasının diğer modellere göre daha yüksek hesaplama maliyetine sahip olmasına rağmen temel değerlendirme metriğinde en başarılı sonucu elde etmesi nedeniyle hiperparametre optimizasyonu aşamasında öncelikli olarak değerlendirilmesine karar verilmiştir.
# 
# Bu aşamada elde edilen sonuçlar başlangıç hiperparametreleriyle gerçekleştirilen çapraz doğrulama sonuçlarını kapsamaktadır. Nihai model performansı, hiperparametre optimizasyonunun tamamlanmasının ardından bağımsız test veri seti üzerinde değerlendirilecektir.

# %% [markdown]
# ## 13. Hiperparametre seçimi
# 
# ### 13.1. Arama tasarımı
# 
# GridSearchCV toplam 36 adayın her birini beş katta denedi. En yüksek ortalama Macro F1 değerini alan ayarlar eğitim kümesinin tamamına yeniden uyarlandı. Ayar seçimi ve karşılaştırma aynı katları kullandığı için doğrulama sonuçlarında iyimserlik oluşabilir.

# %%
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.base import clone
import time

# Optimizasyon sonuçlarının saklanması

optimizasyon_sonuclari = {}
en_iyi_modeller = {}
arama_sonuclari = {}


def hiperparametre_optimizasyonu(
    model_adi,
    model,
    parametreler
):

    # Pipeline oluşturulması

    pipeline = Pipeline(steps=[
        ("on_isleme", clone(on_isleme)),
        ("model", clone(model))
    ])

    kombinasyon_sayisi = len(
        ParameterGrid(parametreler)
    )

    toplam_egitim = (
        kombinasyon_sayisi * cv.get_n_splits()
    )

    print("=" * 65)
    print(f"{model_adi} - HİPERPARAMETRE OPTİMİZASYONU")
    print("=" * 65)

    print("Parametre kombinasyonu:", kombinasyon_sayisi)
    print("Çapraz doğrulama kat sayısı:", cv.get_n_splits())
    print("Toplam çapraz doğrulama eğitimi:", toplam_egitim)
    print("\nOptimizasyon başlatılıyor...\n")

    baslangic = time.perf_counter()

    # GridSearchCV oluşturulması

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parametreler,
        scoring=metrikler,
        refit="Macro_F1",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        return_train_score=True,
        error_score="raise"
    )

    # Optimizasyonun gerçekleştirilmesi

    grid_search.fit(X_train_model, y_train)

    sure = time.perf_counter() - baslangic

    # En iyi modelin kaydedilmesi

    en_iyi_modeller[model_adi] = (
        grid_search.best_estimator_
    )

    sonuc_df = pd.DataFrame(
        grid_search.cv_results_
    )

    arama_sonuclari[model_adi] = sonuc_df

    en_iyi_idx = grid_search.best_index_

    baslangic_skor = model_sonuclari[
        model_adi
    ]["Macro_F1"]

    yeni_skor = grid_search.best_score_

    fark = (yeni_skor - baslangic_skor) * 100

    # Performans sonuçlarının saklanması

    optimizasyon_sonuclari[model_adi] = {

        **{
            metrik: sonuc_df.loc[
                en_iyi_idx,
                f"mean_test_{metrik}"
            ]
            for metrik in metrikler
        },

        "Train_Macro_F1": sonuc_df.loc[
            en_iyi_idx,
            "mean_train_Macro_F1"
        ],

        "Macro_F1_Std": sonuc_df.loc[
            en_iyi_idx,
            "std_test_Macro_F1"
        ],

        "Optimizasyon_Suresi": round(sure, 2),

        "Fark_Yuzde_Puan": fark,

        "En_Iyi_Parametreler": grid_search.best_params_
    }

    print("\n" + "=" * 65)
    print("OPTİMİZASYON SONUÇLARI")
    print("=" * 65)

    print("\nEn iyi parametreler:")

    for parametre, deger in grid_search.best_params_.items():
        print(f"{parametre}: {deger}")

    print(f"\nBaşlangıç Macro F1: {baslangic_skor:.4f}")

    print(f"Optimize edilmiş Macro F1: {yeni_skor:.4f}")

    print(f"Performans farkı: {fark:+.2f} yüzde puan")

    print(f"Toplam süre: {sure:.2f} saniye")

    # En iyi 5 kombinasyon

    print("\nEn başarılı 5 parametre kombinasyonu:")

    display(
        sonuc_df.sort_values(
            "rank_test_Macro_F1"
        )[
            [
                "params",
                "mean_train_Macro_F1",
                "mean_test_Macro_F1",
                "std_test_Macro_F1",
                "rank_test_Macro_F1"
            ]
        ].head(5).round(4)
    )

    return grid_search


print("Optimizasyon fonksiyonu başarıyla oluşturuldu.")

# %% [markdown]
# ### 13.2. Lojistik regresyon

# %%
# Logistic Regression parametre aralığı

lr_parametreler = {

    "model__C": [
        0.01,
        0.1,
        1,
        10,
        100
    ],

    "model__class_weight": [
        None,
        "balanced"
    ]
}

# Optimizasyon işleminin başlatılması

lr_grid = hiperparametre_optimizasyonu(
    model_adi="Logistic Regression",
    model=logistic_model,
    parametreler=lr_parametreler
)

# %%
# Logistic Regression performans karşılaştırması

lr_karsilastirma = pd.DataFrame({

    "Optimizasyon Öncesi": {
        metrik: model_sonuclari[
            "Logistic Regression"
        ][metrik]
        for metrik in metrikler
    },

    "Optimizasyon Sonrası": {
        metrik: optimizasyon_sonuclari[
            "Logistic Regression"
        ][metrik]
        for metrik in metrikler
    }

})

lr_karsilastirma["Fark (Yüzde Puan)"] = (

    lr_karsilastirma["Optimizasyon Sonrası"] -
    lr_karsilastirma["Optimizasyon Öncesi"]

) * 100

print("=" * 65)
print("LOGISTIC REGRESSION OPTİMİZASYON KARŞILAŞTIRMASI")
print("=" * 65)

display(lr_karsilastirma.round(4))

# Eğitim ve doğrulama performansı

egitim_skor = optimizasyon_sonuclari[
    "Logistic Regression"
]["Train_Macro_F1"]

dogrulama_skor = optimizasyon_sonuclari[
    "Logistic Regression"
]["Macro_F1"]

print("\nEğitim ve Doğrulama Karşılaştırması")

print(f"Eğitim Macro F1: {egitim_skor:.4f}")

print(f"Doğrulama Macro F1: {dogrulama_skor:.4f}")

print(
    f"Skor farkı: "
    f"{(egitim_skor - dogrulama_skor) * 100:.2f} yüzde puan"
)

# %% [markdown]
# C = 0,1 ve dengeli sınıf ağırlıkları Macro F1 değerini %63,94’ten %64,48’e yükseltti. Pozitif sınıf duyarlılığı %77,32’den %66,38’e geriledi.

# %% [markdown]
# ### 13.3. Karar ağacı

# %%
# Decision Tree hiperparametre aralığı

tree_parametreler = {

    "model__max_depth": [
        5,
        10,
        15
    ],

    "model__min_samples_split": [
        10,
        20
    ],

    "model__min_samples_leaf": [
        2,
        5,
        10
    ]
}

# Decision Tree optimizasyonu

tree_grid = hiperparametre_optimizasyonu(
    "Decision Tree",
    tree_model,
    tree_parametreler
)

# %%
# Decision Tree performans karşılaştırması

tree_karsilastirma = pd.DataFrame({

    "Optimizasyon Öncesi": {
        metrik: model_sonuclari[
            "Decision Tree"
        ][metrik]
        for metrik in metrikler
    },

    "Optimizasyon Sonrası": {
        metrik: optimizasyon_sonuclari[
            "Decision Tree"
        ][metrik]
        for metrik in metrikler
    }

})

tree_karsilastirma["Fark (Yüzde Puan)"] = (

    tree_karsilastirma["Optimizasyon Sonrası"] -
    tree_karsilastirma["Optimizasyon Öncesi"]

) * 100

print("=" * 65)
print("DECISION TREE OPTİMİZASYON KARŞILAŞTIRMASI")
print("=" * 65)

display(tree_karsilastirma.round(4))

# Aşırı öğrenme kontrolü

egitim_skor = optimizasyon_sonuclari[
    "Decision Tree"
]["Train_Macro_F1"]

dogrulama_skor = optimizasyon_sonuclari[
    "Decision Tree"
]["Macro_F1"]

print("\nEğitim ve Doğrulama Karşılaştırması")

print(f"Eğitim Macro F1: {egitim_skor:.4f}")

print(f"Doğrulama Macro F1: {dogrulama_skor:.4f}")

print(
    f"Skor farkı: "
    f"{(egitim_skor - dogrulama_skor) * 100:.2f} yüzde puan"
)

# %%
# Ağaç derinliğine göre performans analizi

tree_analiz = arama_sonuclari["Decision Tree"].copy()

tree_analiz["Derinlik"] = (
    tree_analiz["param_model__max_depth"]
    .astype(int)
)

derinlik_ozet = tree_analiz.groupby(
    "Derinlik"
)[
    [
        "mean_train_Macro_F1",
        "mean_test_Macro_F1"
    ]
].mean() * 100

plt.figure(figsize=(10, 5))

plt.plot(
    derinlik_ozet.index,
    derinlik_ozet["mean_train_Macro_F1"],
    marker="o",
    markersize=8,
    linewidth=2.5,
    color="#457B9D",
    label="Eğitim Macro F1"
)

plt.plot(
    derinlik_ozet.index,
    derinlik_ozet["mean_test_Macro_F1"],
    marker="s",
    markersize=8,
    linewidth=2.5,
    color="#2A9D8F",
    label="Doğrulama Macro F1"
)

plt.fill_between(
    derinlik_ozet.index.to_numpy(),
    derinlik_ozet["mean_train_Macro_F1"].to_numpy(),
    derinlik_ozet["mean_test_Macro_F1"].to_numpy(),
    color="#E9A23B",
    alpha=0.15
)

plt.title(
    "Karar Ağacı Derinliğinin Performansa Etkisi",
    pad=15
)

plt.xlabel("Maksimum Ağaç Derinliği")
plt.ylabel("Ortalama Macro F1-Score (%)")

plt.xticks([5, 10, 15])
plt.legend()
plt.grid(alpha=0.3)

sns.despine()
plt.tight_layout()

plt.savefig(
    "13_3_Decision_Tree_Overfitting.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

display(derinlik_ozet.round(2))

# %% [markdown]
# Derinlik 10’dan 15’e çıkınca ortalama eğitim Macro F1 değeri %69,57’den %77,13’e yükselirken doğrulama sonucu %62,75’ten %61,29’a indi. Derinlik 10, en az 20 bölünme örneği ve yaprak başına en az 5 gözlem içeren tekil aday %62,81 ile öne çıktı.

# %% [markdown]
# ### 13.4. Rastgele orman

# %%
# Random Forest hiperparametre aralığı

rf_parametreler = {

    "model__n_estimators": [
        100,
        200
    ],

    "model__max_depth": [
        15,
        20
    ],

    "model__min_samples_leaf": [
        1,
        2
    ]
}

# Random Forest optimizasyonunun başlatılması

rf_grid = hiperparametre_optimizasyonu(
    "Random Forest",
    rf_model,
    rf_parametreler
)

# %%
# Random Forest performans karşılaştırması

rf_karsilastirma = pd.DataFrame({

    "Optimizasyon Öncesi": {
        metrik: model_sonuclari[
            "Random Forest"
        ][metrik]
        for metrik in metrikler
    },

    "Optimizasyon Sonrası": {
        metrik: optimizasyon_sonuclari[
            "Random Forest"
        ][metrik]
        for metrik in metrikler
    }

})

rf_karsilastirma["Fark (Yüzde Puan)"] = (

    rf_karsilastirma["Optimizasyon Sonrası"] -
    rf_karsilastirma["Optimizasyon Öncesi"]

) * 100

print("=" * 65)
print("RANDOM FOREST OPTİMİZASYON KARŞILAŞTIRMASI")
print("=" * 65)

display(rf_karsilastirma.round(4))

# Aşırı öğrenme kontrolü

egitim_skor = optimizasyon_sonuclari[
    "Random Forest"
]["Train_Macro_F1"]

dogrulama_skor = optimizasyon_sonuclari[
    "Random Forest"
]["Macro_F1"]

print("\nEğitim ve Doğrulama Karşılaştırması")

print(f"Eğitim Macro F1: {egitim_skor:.4f}")

print(f"Doğrulama Macro F1: {dogrulama_skor:.4f}")

print(
    f"Skor farkı: "
    f"{(egitim_skor - dogrulama_skor) * 100:.2f} yüzde puan"
)

# %% [markdown]
# 200 ağaç, 20 derinlik ve yaprak başına en az bir gözlem ile doğrulama Macro F1 değeri %66,82 oldu. Başlangıca göre kazanç 0,25 yüzde puanla sınırlı kaldı.

# %%
# Optimizasyon sonuçlarının kaydedilmesi

import joblib

optimizasyon_df = pd.DataFrame(
    optimizasyon_sonuclari
).T

optimizasyon_df.to_csv(
    "ZeroX_Optimizasyon_Sonuclari.csv",
    encoding="utf-8-sig"
)

# Her modelin parametre arama sonuçları

for model_adi, sonuc in arama_sonuclari.items():

    dosya_adi = model_adi.replace(" ", "_")

    sonuc.to_csv(
        f"ZeroX_{dosya_adi}_GridSearch.csv",
        index=False,
        encoding="utf-8-sig"
    )

# Eğitilmiş modellerin kaydedilmesi

joblib.dump(
    en_iyi_modeller,
    "ZeroX_Optimize_Modeller.joblib",
    compress=3
)

print("Optimizasyon sonuçları kaydedildi.")
print("Eğitilmiş modeller kaydedildi.")

# %%
# Bu çalışmada üretilen model ve özet dosyalarını arşivle
yedek_dosyalar = ["ZeroX_Baslangic_Model_Sonuclari.csv", "ZeroX_Capraz_Dogrulama_Sonuclari.csv",
                  "ZeroX_Optimizasyon_Sonuclari.csv", "ZeroX_Optimize_Modeller.joblib"]
yedek_dosyalar += ["ZeroX_" + ad.replace(" ", "_") + "_GridSearch.csv" for ad in arama_sonuclari]
with zipfile.ZipFile("ZeroX_Model_Yedekleri.zip", "w", zipfile.ZIP_DEFLATED) as arsiv:
    for dosya in yedek_dosyalar:
        arsiv.write(dosya)
print("Yedek dosyası oluşturuldu.")

# %% [markdown]
# ### 13.5. Optimizasyonun katkısı

# %%
# Optimizasyon öncesi ve sonrası karşılaştırma

opt_modeller = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest"
]

opt_karsilastirma = []

for model in opt_modeller:

    once = model_sonuclari[model]["Macro_F1"]

    sonra = optimizasyon_sonuclari[model]["Macro_F1"]

    opt_karsilastirma.append({

        "Model": model,

        "Önceki Macro F1 (%)": once * 100,

        "Yeni Macro F1 (%)": sonra * 100,

        "İyileşme (Yüzde Puan)": (sonra - once) * 100,

        "Eğitim Macro F1 (%)":
            optimizasyon_sonuclari[model][
                "Train_Macro_F1"
            ] * 100,

        "Optimizasyon Süresi (sn)":
            optimizasyon_sonuclari[model][
                "Optimizasyon_Suresi"
            ]
    })

opt_karsilastirma_df = pd.DataFrame(
    opt_karsilastirma
)

print("=" * 75)
print("HİPERPARAMETRE OPTİMİZASYONU GENEL SONUÇLARI")
print("=" * 75)

display(opt_karsilastirma_df.round(2))

# %%
# Optimizasyon öncesi ve sonrası grafik

x = np.arange(len(opt_modeller))
width = 0.32

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - width / 2,
    opt_karsilastirma_df["Önceki Macro F1 (%)"],
    width,
    label="Optimizasyon Öncesi",
    color="#457B9D"
)

bars2 = ax.bar(
    x + width / 2,
    opt_karsilastirma_df["Yeni Macro F1 (%)"],
    width,
    label="Optimizasyon Sonrası",
    color="#2A9D8F"
)

ax.bar_label(
    bars1,
    fmt="%.2f",
    padding=4,
    fontsize=11,
    fontweight="bold"
)

ax.bar_label(
    bars2,
    fmt="%.2f",
    padding=4,
    fontsize=11,
    fontweight="bold"
)

ax.set_title(
    "Hiperparametre Optimizasyonunun Model Performansına Etkisi",
    pad=20
)

ax.set_ylabel("Macro F1-Score (%)")
ax.set_xlabel("Makine Öğrenmesi Modelleri")

ax.set_xticks(x)
ax.set_xticklabels(opt_modeller)

ax.set_ylim(0, 85)

ax.legend(loc="upper left")
ax.grid(axis="x", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "13_5_Optimizasyon_Karsilastirma.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# ### 13.6. Eğitim ve doğrulama farkı

# %%
# Eğitim ve doğrulama performanslarının karşılaştırılması

train_scores = np.array([
    optimizasyon_sonuclari[m]["Train_Macro_F1"] * 100
    for m in opt_modeller
])

validation_scores = np.array([
    optimizasyon_sonuclari[m]["Macro_F1"] * 100
    for m in opt_modeller
])

farklar = train_scores - validation_scores

x = np.arange(len(opt_modeller))
width = 0.32

fig, ax = plt.subplots(figsize=(12, 6))

bars1 = ax.bar(
    x - width / 2,
    train_scores,
    width,
    label="Eğitim Macro F1",
    color="#457B9D"
)

bars2 = ax.bar(
    x + width / 2,
    validation_scores,
    width,
    label="Doğrulama Macro F1",
    color="#2A9D8F"
)

ax.bar_label(
    bars1,
    fmt="%.2f",
    padding=3,
    fontweight="bold"
)

ax.bar_label(
    bars2,
    fmt="%.2f",
    padding=3,
    fontweight="bold"
)

for i, fark in enumerate(farklar):

    ax.text(
        i,
        max(train_scores[i], validation_scores[i]) + 7,
        f"Fark: {fark:.2f} puan",
        ha="center",
        fontsize=11,
        fontweight="bold",
        color="#B23A48"
    )

ax.set_title(
    "Modellerin Eğitim ve Doğrulama Performansları",
    pad=20
)

ax.set_ylabel("Macro F1-Score (%)")

ax.set_xticks(x)
ax.set_xticklabels(opt_modeller)

ax.set_ylim(0, 112)
ax.set_yticks(np.arange(0, 101, 10))

ax.legend(loc="upper left")

ax.grid(axis="x", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "13_6_Overfitting_Analizi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Sayısal sonuçlar

overfitting_df = pd.DataFrame({
    "Model": opt_modeller,
    "Eğitim (%)": train_scores,
    "Doğrulama (%)": validation_scores,
    "Fark (Yüzde Puan)": farklar
})

display(overfitting_df.round(2))

# %%
# En başarılı hiperparametrelerin gösterilmesi

print("=" * 65)
print("MODELLERİN EN İYİ HİPERPARAMETRELERİ")
print("=" * 65)

for model, sonuc in optimizasyon_sonuclari.items():

    print(f"\n{model}")
    print("-" * 45)

    for parametre, deger in sonuc[
        "En_Iyi_Parametreler"
    ].items():

        print(
            f"{parametre.replace('model__', '')}: {deger}"
        )

    print(
        f"Macro F1-Score: "
        f"%{sonuc['Macro_F1'] * 100:.2f}"
    )

    print(
        f"Optimizasyon süresi: "
        f"{sonuc['Optimizasyon_Suresi']:.2f} saniye"
    )

# %% [markdown]
# En büyük kazanç lojistik regresyonda görüldü (+0,54 puan). Eğitim ve doğrulama arasındaki fark lojistik regresyonda 0,40, karar ağacında 6,66 ve rastgele ormanda 27,15 yüzde puandı. Rastgele orman en yüksek doğrulama başarısına rağmen aşırı öğrenme eğilimi gösterdi.

# %% [markdown]
# ### 13.7. Extra Trees (ikinci topluluk modeli)
# 
# Extra Trees, Random Forest ile aynı katlarda önce başlangıç ayarlarıyla, ardından küçük bir parametre aramasıyla değerlendirildi. Arama yalnızca eğitim verisini kullanır.

# %%
from sklearn.ensemble import ExtraTreesClassifier

et_model = ExtraTreesClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=1
)

et_sonuc = model_degerlendir("Extra Trees", et_model)

et_grid = hiperparametre_optimizasyonu(
    "Extra Trees",
    et_model,
    {
        "model__max_depth": [20, None],
        "model__min_samples_leaf": [1, 2, 5]
    }
)

# %% [markdown]
# ### 13.8. Sınıf ağırlığının etkisi
# 
# Sınıf dağılımı yaklaşık %55,5 / %44,5’tir. Ağaç tabanlı modellerde `class_weight` kullanmanın etkisi, seçilmiş parametreler sabit tutularak eğitim katlarında karşılaştırıldı. Lojistik regresyonda bu seçenek parametre aramasında zaten denenmişti.

# %%
agirlik_satirlari = []

for model_adi in ["Decision Tree", "Random Forest", "Extra Trees"]:
    for agirlik in [None, "balanced"]:
        aday = clone(en_iyi_modeller[model_adi])
        aday.set_params(model__class_weight=agirlik)
        skor = cross_validate(
            aday, X_train_model, y_train, cv=cv, n_jobs=-1,
            scoring={"Macro_F1": "f1_macro", "Negatif_Recall": make_scorer(recall_score, pos_label=0)}
        )
        agirlik_satirlari.append({
            "Model": model_adi,
            "class_weight": "balanced" if agirlik else "yok",
            "Macro F1": skor["test_Macro_F1"].mean(),
            "Macro F1 std": skor["test_Macro_F1"].std(ddof=1),
            "Negatif sınıf recall": skor["test_Negatif_Recall"].mean()
        })

agirlik_df = pd.DataFrame(agirlik_satirlari)
display(agirlik_df.round(4))
agirlik_df.to_csv("ZeroX_Sinif_Agirligi.csv", index=False, encoding="utf-8-sig")

# %% [markdown]
# Dengeli sınıf ağırlığı üç modelde de Macro F1 değerini artırdı. En yüksek sonuç Random Forest’ta görüldü. Macro F1 %66,82’den %67,80’e, negatif sınıf duyarlılığı %53,37’den %59,60’a çıktı.
# 
# Bu karşılaştırma bir duyarlılık denemesidir. Nihai model ilk test değerlendirmesinden önce belirlendiği için bu sonuçlara göre değiştirilmedi.

# %% [markdown]
# ## 14. Oyun açıklamalarının tahmine katkısı
# 
# ### 14.1. Metin kapsamı
# 
# 62 eksik açıklama boş metinle temsil edildi. Açıklamaların medyanı 212 kelimeydi. Metnin uzunluğuna ek olarak içeriğinin ne kadar bilgi taşıdığını ölçüyoruz.

# %%
import re
import pandas as pd
import numpy as np

# Eğitim verisindeki açıklamaların incelenmesi

metin_df = pd.DataFrame(index=X_train.index)

metin_df["Aciklama"] = (
    X_train["About the game"]
    .fillna("")
    .astype(str)
    .str.strip()
)

# Karakter sayısı
metin_df["Karakter_Sayisi"] = (
    metin_df["Aciklama"].str.len()
)

# Kelime sayısı
metin_df["Kelime_Sayisi"] = (
    metin_df["Aciklama"].str.split().str.len()
)

# HTML etiketi kontrolü
metin_df["HTML_Iceriyor"] = (
    metin_df["Aciklama"]
    .str.contains(r"<[^>]+>", regex=True)
)

# Hedef değişken
metin_df["Hedef"] = y_train

print("=" * 60)
print("METİNSEL VERİ ANALİZİ")
print("=" * 60)

print("Toplam oyun sayısı:", len(metin_df))

print(
    "Eksik açıklama sayısı:",
    X_train["About the game"].isna().sum()
)

print(
    "Boş veya eksik açıklama sayısı:",
    (metin_df["Karakter_Sayisi"] == 0).sum()
)

print(
    "HTML etiketi içeren açıklama sayısı:",
    metin_df["HTML_Iceriyor"].sum()
)

print(
    "Ortalama karakter sayısı:",
    round(metin_df["Karakter_Sayisi"].mean(), 2)
)

print(
    "Ortalama kelime sayısı:",
    round(metin_df["Kelime_Sayisi"].mean(), 2)
)

print("\nİstatistiksel Özet")

display(
    metin_df[
        ["Karakter_Sayisi", "Kelime_Sayisi"]
    ].describe().round(2)
)

print("\nÖrnek Oyun Açıklamaları")

for i, metin in enumerate(
    metin_df["Aciklama"].head(3),
    start=1
):
    print(f"\nÖrnek {i}")
    print("-" * 50)
    print(metin[:400])

# %% [markdown]
# ### 14.2. Metin uzunluğu

# %%
# Metin uzunluklarının görselleştirilmesi

ust_sinir = metin_df["Kelime_Sayisi"].quantile(0.99)

metin_grafik = metin_df[
    metin_df["Kelime_Sayisi"] <= ust_sinir
].copy()

metin_grafik["Sinif"] = metin_grafik["Hedef"].map({
    0: "Diğer Oyunlar",
    1: "Çok Olumlu"
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

# Histogram

sns.histplot(
    data=metin_grafik,
    x="Kelime_Sayisi",
    bins=50,
    kde=True,
    color="#2A9D8F",
    ax=axes[0]
)

axes[0].set_title(
    "Oyun Açıklamalarının Kelime Dağılımı"
)

axes[0].set_xlabel("Kelime Sayısı")
axes[0].set_ylabel("Oyun Sayısı")

# Kutu grafiği

sns.boxplot(
    data=metin_grafik,
    x="Sinif",
    y="Kelime_Sayisi",
    hue="Sinif",
    palette=["#457B9D", "#2A9D8F"],
    legend=False,
    ax=axes[1]
)

axes[1].set_title(
    "Sınıflara Göre Açıklama Uzunluğu"
)

axes[1].set_xlabel("Oyun Sınıfı")
axes[1].set_ylabel("Kelime Sayısı")

sns.despine()
plt.tight_layout()

plt.savefig(
    "14_2_Metin_Uzunlugu_Analizi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Tüm eğitim verisi üzerinden sınıf istatistikleri

print("\nSINIFLARA GÖRE METİN İSTATİSTİKLERİ")

display(
    metin_df.groupby("Hedef")["Kelime_Sayisi"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(2)
)

# %% [markdown]
# Medyan açıklama uzunluğu iki sınıfta 212 ve 211 kelimeydi. Dağılımlar büyük ölçüde örtüşüyor. Grafikte en uzun %1’lik bölüm dışarıda tutuldu, hesaplamalarda tüm gözlemler korundu.

# %% [markdown]
# ### 14.3. Metin temizleme

# %%
import re
import html

# Metin ön işleme fonksiyonu

def metin_temizle(metin):

    if pd.isna(metin):
        return ""

    metin = str(metin)

    # HTML karakterlerini dönüştürme
    metin = html.unescape(metin)

    # Küçük harfe dönüştürme
    metin = metin.lower()

    # URL temizleme
    metin = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        metin
    )

    # HTML etiketlerinin temizlenmesi
    metin = re.sub(r"<[^>]+>", " ", metin)

    # Noktalama işaretlerinin temizlenmesi
    metin = re.sub(r"[\W_]+", " ", metin)

    # Fazla boşlukların kaldırılması
    metin = re.sub(r"\s+", " ", metin)

    return metin.strip()


# Temizleme işleminin uygulanması

metin_df["Temiz_Aciklama"] = (
    metin_df["Aciklama"].apply(metin_temizle)
)

print("=" * 60)
print("METİN ÖN İŞLEME SONUÇLARI")
print("=" * 60)

for i in range(3):

    print(f"\nÖRNEK {i+1}")

    print("\nOrijinal Metin:")
    print(metin_df["Aciklama"].iloc[i][:300])

    print("\nTemizlenmiş Metin:")
    print(metin_df["Temiz_Aciklama"].iloc[i][:300])

    print("-" * 60)

print("\nToplam kayıt sayısı:", len(metin_df))

print(
    "Temizleme sonrası boş metin sayısı:",
    (metin_df["Temiz_Aciklama"] == "").sum()
)

# %% [markdown]
# ### 14.4. TF-IDF dönüşümü
# 
# Tek sözcükler ve ikililer için en fazla 3.000 terim seçildi. Beşten az belgede veya belgelerin %95’inden fazlasında görülen terimler elendi. Aşağıdaki kontrol sadece ilk eğitim katını kullanır.

# %%
from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDF dönüştürücüsü

tfidf_vectorizer = TfidfVectorizer(

    max_features=3000,

    min_df=5,

    max_df=0.95,

    ngram_range=(1, 2),

    stop_words="english",

    sublinear_tf=True,

    norm="l2",

    lowercase=False,

    preprocessor=metin_temizle
)

print("TF-IDF dönüştürücüsü başarıyla oluşturuldu.")

# %%
# İlk çapraz doğrulama katının eğitim indeksleri

ilk_train_idx, ilk_val_idx = next(
    cv.split(X_train_model, y_train)
)

# Yalnızca kontrol amaçlı dönüştürücü

tfidf_kontrol = clone(tfidf_vectorizer)

kontrol_metinleri = (
    X_train["About the game"]
    .fillna("")
    .iloc[ilk_train_idx]
)

# TF-IDF dönüşümü

tfidf_matris = tfidf_kontrol.fit_transform(
    kontrol_metinleri
)

# Özellik isimleri

kelimeler = tfidf_kontrol.get_feature_names_out()

# Seyreklik oranı

seyreklik = (
    1 - tfidf_matris.nnz /
    (tfidf_matris.shape[0] * tfidf_matris.shape[1])
) * 100

print("=" * 60)
print("TF-IDF DÖNÜŞÜM SONUÇLARI")
print("=" * 60)

print("Doküman sayısı:", tfidf_matris.shape[0])

print("Metinsel özellik sayısı:", tfidf_matris.shape[1])

print("Matris boyutu:", tfidf_matris.shape)

print("Matris türü:", type(tfidf_matris).__name__)

print("Sıfır olmayan eleman sayısı:", tfidf_matris.nnz)

print(f"Seyreklik oranı: %{seyreklik:.2f}")

print("\nİlk 30 metinsel özellik:")

print(kelimeler[:30])

# %% [markdown]
# ### 14.5. Ortalama terim ağırlıkları

# %%
# Ortalama TF-IDF ağırlıklarının hesaplanması

ortalama_tfidf = np.asarray(
    tfidf_matris.mean(axis=0)
).ravel()

tfidf_df = pd.DataFrame({

    "Terim": kelimeler,

    "Ortalama_TFIDF": ortalama_tfidf

})

# En yüksek ağırlıklı 20 terim

en_iyi_terimler = (
    tfidf_df
    .sort_values("Ortalama_TFIDF", ascending=False)
    .head(20)
)

# Görselleştirme

plt.figure(figsize=(11, 8))

ax = sns.barplot(
    data=en_iyi_terimler,
    x="Ortalama_TFIDF",
    y="Terim",
    hue="Terim",
    palette="viridis",
    legend=False
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.4f",
        padding=4,
        fontsize=9
    )

plt.title(
    "Oyun Açıklamalarında En Yüksek Ortalama TF-IDF Ağırlığına Sahip 20 Terim",
    pad=20,
    fontsize=13
)

plt.xlabel("Ortalama TF-IDF Ağırlığı")
plt.ylabel("Terimler")

plt.xlim(
    0,
    en_iyi_terimler["Ortalama_TFIDF"].max() * 1.20
)

sns.despine()
plt.tight_layout()

plt.savefig(
    "14_5_TFIDF_Terim_Analizi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

display(
    en_iyi_terimler
    .reset_index(drop=True)
    .round(5)
)

# %% [markdown]
# İlk katın 19.405 açıklamasından 3.000 sütun üretildi. Matrisin %97,34’ü sıfırdı. Game, world ve new en yüksek ortalama ağırlıkları aldı. Bu sıralama terimlerin hedef sınıfı ne kadar iyi ayırdığını ölçmez.

# %% [markdown]
# ### 14.6. Metin ve mağaza özelliklerinin birlikte kullanımı
# 
# Aynı C = 0,1 ve dengeli sınıf ağırlıklarıyla iki lojistik regresyon karşılaştırıldı. Her katta terimler ve IDF ağırlıkları sadece o katın eğitim bölümünde öğrenildi.

# %%
# Mevcut model girdilerinin kopyalanması

X_train_tfidf = X_train_model.copy()

# Oyun açıklamalarının eklenmesi

X_train_tfidf["About the game"] = (
    X_train["About the game"]
    .fillna("")
    .astype(str)
)

print("=" * 60)
print("TF-IDF MODEL VERİ SETİ")
print("=" * 60)

print("Önceki veri boyutu:", X_train_model.shape)

print("Yeni veri boyutu:", X_train_tfidf.shape)

print(
    "Eksik açıklama sayısı:",
    X_train_tfidf["About the game"].isna().sum()
)

print(
    "İndeks uyumluluğu:",
    X_train_tfidf.index.equals(y_train.index)
)

# %%
# Mevcut özellikler ve TF-IDF dönüşümünün birleştirilmesi

tfidf_on_isleme = ColumnTransformer(

    transformers=[

        ("mevcut_ozellikler",
         clone(on_isleme),
         model_ozellikleri),

        ("metin",
         clone(tfidf_vectorizer),
         "About the game")

    ],

    remainder="drop",

    sparse_threshold=1.0
)

# Optimize edilmiş Logistic Regression modeli

tfidf_logistic = LogisticRegression(
    C=0.1,
    class_weight="balanced",
    max_iter=2000,
    solver="lbfgs",
    random_state=RANDOM_STATE
)

# Yeni Pipeline

tfidf_pipeline = Pipeline(steps=[

    ("on_isleme", tfidf_on_isleme),

    ("model", tfidf_logistic)

])

print("TF-IDF Pipeline başarıyla oluşturuldu.")

display(tfidf_pipeline)

# %%
from sklearn.metrics import (
    precision_recall_curve,
    auc
)

# PR eğrisi altındaki alan

def pr_auc_scorer(estimator, X, y):

    olasilik = estimator.predict_proba(X)[:, 1]

    precision, recall, _ = precision_recall_curve(
        y,
        olasilik
    )

    return auc(recall, precision)


# Genişletilmiş değerlendirme metrikleri

genis_metrikler = metrikler.copy()

genis_metrikler["Average_Precision"] = (
    "average_precision"
)

genis_metrikler["PR_AUC"] = pr_auc_scorer


print("=" * 65)
print("TF-IDF + LOGISTIC REGRESSION MODEL EĞİTİMİ")
print("=" * 65)

baslangic = time.perf_counter()

# 5 katlı çapraz doğrulama

tfidf_cv_sonuc = cross_validate(

    estimator=tfidf_pipeline,

    X=X_train_tfidf,

    y=y_train,

    cv=cv,

    scoring=genis_metrikler,

    return_train_score=True,

    n_jobs=-1,

    verbose=2,

    error_score="raise"
)

tfidf_sure = time.perf_counter() - baslangic

# Kat bazlı sonuçlar

tfidf_kat_df = pd.DataFrame({

    metrik: tfidf_cv_sonuc[f"test_{metrik}"]

    for metrik in genis_metrikler

})

tfidf_kat_df.index = [
    f"Kat {i}" for i in range(1, 6)
]

print("\nKat Bazlı Performans Sonuçları")

display(tfidf_kat_df.round(4))

# Genel performans sonuçları

tfidf_ozet = pd.DataFrame({

    "Ortalama": tfidf_kat_df.mean(),

    "Standart Sapma": tfidf_kat_df.std(ddof=1)

})

print("\nGenel Performans Sonuçları")

display(tfidf_ozet.round(4))

# Overfitting kontrolü

tfidf_train_skor = np.mean(
    tfidf_cv_sonuc["train_Macro_F1"]
)

tfidf_val_skor = np.mean(
    tfidf_cv_sonuc["test_Macro_F1"]
)

print("\nEğitim ve Doğrulama Karşılaştırması")

print(f"Eğitim Macro F1: {tfidf_train_skor:.4f}")

print(f"Doğrulama Macro F1: {tfidf_val_skor:.4f}")

print(
    f"Performans farkı: "
    f"{(tfidf_train_skor - tfidf_val_skor) * 100:.2f} "
    "yüzde puan"
)

print(f"\nToplam çalışma süresi: {tfidf_sure:.2f} saniye")

# %% [markdown]
# ### 14.7. Kontrollü karşılaştırma

# %%
# TF-IDF öncesi ve sonrası karşılaştırma

tfidf_karsilastirma = pd.DataFrame({

    "TF-IDF Öncesi": {

        metrik: optimizasyon_sonuclari[
            "Logistic Regression"
        ][metrik]

        for metrik in metrikler
    },

    "TF-IDF Sonrası": {

        metrik: tfidf_ozet.loc[
            metrik, "Ortalama"
        ]

        for metrik in metrikler
    }

})

tfidf_karsilastirma["Fark (Yüzde Puan)"] = (

    tfidf_karsilastirma["TF-IDF Sonrası"] -
    tfidf_karsilastirma["TF-IDF Öncesi"]

) * 100

print("=" * 65)
print("TF-IDF PERFORMANS KARŞILAŞTIRMASI")
print("=" * 65)

display(tfidf_karsilastirma.round(4))

tfidf_fark = tfidf_karsilastirma.loc[
    "Macro_F1",
    "Fark (Yüzde Puan)"
]

print(
    f"\nMacro F1 değişimi: "
    f"{tfidf_fark:+.2f} yüzde puan"
)

# %%
# TF-IDF öncesi ve sonrası performans karşılaştırması

metrik_adlari = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "Macro F1",
    "ROC-AUC"
]

x = np.arange(len(metrik_adlari))
width = 0.35

fig, ax = plt.subplots(figsize=(13, 6))

bars1 = ax.bar(
    x - width / 2,
    tfidf_karsilastirma["TF-IDF Öncesi"] * 100,
    width,
    label="TF-IDF Öncesi",
    color="#457B9D"
)

bars2 = ax.bar(
    x + width / 2,
    tfidf_karsilastirma["TF-IDF Sonrası"] * 100,
    width,
    label="TF-IDF Sonrası",
    color="#2A9D8F"
)

ax.bar_label(
    bars1,
    fmt="%.2f",
    padding=3,
    fontsize=10,
    fontweight="bold"
)

ax.bar_label(
    bars2,
    fmt="%.2f",
    padding=3,
    fontsize=10,
    fontweight="bold"
)

ax.set_title(
    "TF-IDF Özelliklerinin Sınıflandırma Performansına Etkisi",
    pad=20
)

ax.set_ylabel("Performans (%)")
ax.set_xlabel("Değerlendirme Metrikleri")

ax.set_xticks(x)
ax.set_xticklabels(metrik_adlari)

ax.set_ylim(0, 90)

ax.legend(loc="upper left")

ax.grid(axis="x", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "14_7_TFIDF_Performans_Karsilastirma.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# TF-IDF ile Macro F1 %64,48’den %66,58’e çıktı. Aynı sınıflandırıcıda 2,10 puanlık bu fark, yalnızca hiperparametre ayarıyla elde edilen 0,54 puanlık kazançtan büyüktü.

# %% [markdown]
# ## 15. Model seçimi ve hassasiyet–duyarlılık analizi
# 
# ### 15.1. PR-AUC ve Average Precision (AP)
# 
# Trapez yöntemi PR noktaları arasını doğrusal birleştirir. AP ise precision değerlerini recall artışlarıyla ağırlıklandırır [3]. Her iki ölçüt de aynı katlarda raporlandı.

# %%
# PR-AUC değerlendirmesi için modeller

pr_modeller = {

    "Dummy Classifier": Pipeline(steps=[
        ("on_isleme", clone(on_isleme)),
        ("model", clone(dummy_model))
    ]),

    "Logistic Regression": clone(
        en_iyi_modeller["Logistic Regression"]
    ),

    "Decision Tree": clone(
        en_iyi_modeller["Decision Tree"]
    ),

    "Random Forest": clone(
        en_iyi_modeller["Random Forest"]
    ),

    "Extra Trees": clone(
        en_iyi_modeller["Extra Trees"]
    )
}

# Sonuçların saklanması

pr_sonuclari = {}
pr_kat_sonuclari = {}

for model_adi, model in pr_modeller.items():

    print("=" * 65)
    print(f"{model_adi} değerlendiriliyor...")
    print("=" * 65)

    baslangic = time.perf_counter()

    sonuc = cross_validate(

        estimator=model,

        X=X_train_model,

        y=y_train,

        cv=cv,

        scoring=genis_metrikler,

        n_jobs=-1,

        verbose=1,

        error_score="raise"
    )

    sure = time.perf_counter() - baslangic

    kat_df = pd.DataFrame({

        metrik: sonuc[f"test_{metrik}"]

        for metrik in genis_metrikler
    })

    pr_kat_sonuclari[model_adi] = kat_df

    pr_sonuclari[model_adi] = {

        **kat_df.mean().to_dict(),

        "Macro_F1_Std":
            kat_df["Macro_F1"].std(ddof=1),

        "PR_AUC_Std":
            kat_df["PR_AUC"].std(ddof=1),

        "Average_Precision_Std":
            kat_df["Average_Precision"].std(ddof=1)
    }

    print(
        f"Macro F1: "
        f"{kat_df['Macro_F1'].mean():.4f}"
    )

    print(
        f"PR-AUC: "
        f"{kat_df['PR_AUC'].mean():.4f}"
    )

    print(
        f"Average Precision: "
        f"{kat_df['Average_Precision'].mean():.4f}"
    )

    print(f"Çalışma süresi: {sure:.2f} saniye")


# TF-IDF sonuçlarının eklenmesi

pr_kat_sonuclari[
    "Logistic Regression + TF-IDF"
] = tfidf_kat_df.copy()

pr_sonuclari["Logistic Regression + TF-IDF"] = {

    **tfidf_kat_df.mean().to_dict(),

    "Macro_F1_Std":
        tfidf_kat_df["Macro_F1"].std(ddof=1),

    "PR_AUC_Std":
        tfidf_kat_df["PR_AUC"].std(ddof=1),

    "Average_Precision_Std":
        tfidf_kat_df["Average_Precision"].std(ddof=1)
}

print("\nBütün modellerin değerlendirilmesi tamamlandı.")

# %%
# Bütün modellerin karşılaştırılması

nihai_cv_df = pd.DataFrame(pr_sonuclari).T

nihai_cv_df = nihai_cv_df.sort_values(
    "Macro_F1",
    ascending=False
)

print("=" * 75)
print("TÜM MODELLERİN ÇAPRAZ DOĞRULAMA SONUÇLARI")
print("=" * 75)

display(nihai_cv_df.round(4))

# Temel başarı metrikleri

print("\nTEMEL BAŞARI KRİTERLERİ")

display(
    nihai_cv_df[
        [
            "Macro_F1",
            "Macro_F1_Std",
            "PR_AUC",
            "PR_AUC_Std",
            "Average_Precision",
            "ROC_AUC"
        ]
    ].round(4)
)

# En başarılı modeller

for metrik in [
    "Macro_F1",
    "PR_AUC",
    "Average_Precision",
    "ROC_AUC"
]:

    print(
        f"\nEn yüksek {metrik}: "
        f"{nihai_cv_df[metrik].idxmax()}"
    )

    print(
        f"Değer: "
        f"{nihai_cv_df[metrik].max():.4f}"
    )

# Sonuçların kaydedilmesi

nihai_cv_df.to_csv(
    "ZeroX_Nihai_CV_Sonuclari.csv",
    encoding="utf-8-sig"
)

print("\nSonuçlar kaydedildi.")

# %% [markdown]
# Average Precision (AP), PR eğrisi altındaki alanın (PR-AUC) basamaklı toplamla yapılan tahminidir ve bu çalışmada PR-AUC için esas alınmıştır. Rastgele orman 0,7717, referans (Dummy) model 0,5554 AP aldı; önerideki PR-AUC hedefi bu ölçüte göre karşılandı.
# 
# Trapez yöntemiyle hesaplanan PR-AUC referans modelde (1 + 0,5554) / 2 ≈ 0,7777 çıkar. Sabit tahmin veren modelin yalnızca iki uç noktası vardır ve bunların doğrusal birleştirilmesi alanı olduğundan yüksek gösterir. Rastgele ormanın trapez değeri (0,7716) bu yüzden referansın altında görünür; bu değer karşılaştırma için kullanılmamıştır.

# %% [markdown]
# ### 15.2. Adayların karşılaştırılması

# %%
# Nihai model renkleri

nihai_renkler = {
    "Random Forest": "#2A9D8F",
    "Extra Trees": "#D1495B",
    "Logistic Regression + TF-IDF": "#7B61A8",
    "Logistic Regression": "#457B9D",
    "Decision Tree": "#E9A23B",
    "Dummy Classifier": "#94A3B8"
}

# Karşılaştırılacak metrikler

final_metrikler = [
    "Macro_F1",
    "Average_Precision",
    "ROC_AUC"
]

final_metrik_isimleri = [
    "Macro F1-Score",
    "Average Precision",
    "ROC-AUC"
]

x = np.arange(len(final_metrikler))

width = 0.14

fig, ax = plt.subplots(figsize=(15, 7))

for i, model in enumerate(nihai_cv_df.index):

    degerler = nihai_cv_df.loc[
        model, final_metrikler
    ].values * 100

    bars = ax.bar(
        x + (i - 2.5) * width,
        degerler,
        width,
        label=model,
        color=nihai_renkler[model],
        edgecolor="white"
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=9,
        fontweight="bold"
    )

ax.set_title(
    "Nihai Model Adaylarının Performans Karşılaştırması",
    pad=20
)

ax.set_ylabel("Performans (%)")
ax.set_xlabel("Değerlendirme Metrikleri")

ax.set_xticks(x)
ax.set_xticklabels(final_metrik_isimleri)

ax.set_ylim(0, 100)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=3
)

ax.grid(axis="x", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "15_2_Nihai_Model_Karsilastirma.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
# Nihai performans ısı haritası

final_heatmap = nihai_cv_df[
    [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Macro_F1",
        "ROC_AUC",
        "Average_Precision",
        "PR_AUC"
    ]
].copy() * 100

final_heatmap.columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Macro F1",
    "ROC-AUC",
    "AP",
    "PR-AUC"
]

plt.figure(figsize=(15, 6))

sns.heatmap(
    final_heatmap,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    linewidths=1.5,
    linecolor="white",
    vmin=0,
    vmax=100,
    annot_kws={
        "size": 10,
        "weight": "bold"
    },
    cbar_kws={
        "label": "Performans (%)"
    }
)

plt.title(
    "Tüm Model Adaylarının Çapraz Doğrulama Sonuçları",
    pad=20
)

plt.xlabel("Performans Metrikleri")
plt.ylabel("Modeller")

plt.xticks(rotation=0)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "15_2_Nihai_Heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
# Çapraz doğrulama kararlılık analizi

fig, ax = plt.subplots(figsize=(12, 6))

katlar = np.arange(1, 6)

for model in nihai_cv_df.index:

    skorlar = (
        pr_kat_sonuclari[model]["Macro_F1"]
        .to_numpy() * 100
    )

    ax.plot(
        katlar,
        skorlar,
        marker="o",
        linewidth=2.5,
        markersize=7,
        label=model,
        color=nihai_renkler[model]
    )

ax.set_title(
    "Çapraz Doğrulama Katlarına Göre Model Performansları",
    pad=20
)

ax.set_xlabel("Çapraz Doğrulama Katı")
ax.set_ylabel("Macro F1-Score (%)")

ax.set_xticks(katlar)
ax.set_xticklabels([
    "Kat 1", "Kat 2", "Kat 3",
    "Kat 4", "Kat 5"
])

ax.set_ylim(30, 75)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=3
)

ax.grid(alpha=0.3)

sns.despine()
plt.tight_layout()

plt.savefig(
    "15_2_Capraz_Dogrulama_Kararlilik.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
# Bütün metriklerin ortalama ve standart sapmaları

akademik_sonuclar = {}

for model, kat_df in pr_kat_sonuclari.items():

    akademik_sonuclar[model] = {

        metrik:
        f"{kat_df[metrik].mean():.4f} ± "
        f"{kat_df[metrik].std(ddof=1):.4f}"

        for metrik in genis_metrikler
    }

akademik_tablo = pd.DataFrame(
    akademik_sonuclar
).T

akademik_tablo = akademik_tablo.loc[
    nihai_cv_df.index
]

print("=" * 75)
print("ORTALAMA ± STANDART SAPMA SONUÇLARI")
print("=" * 75)

display(akademik_tablo)

akademik_tablo.to_csv(
    "ZeroX_Akademik_Performans_Tablosu.csv",
    encoding="utf-8-sig"
)

print("\nAkademik performans tablosu kaydedildi.")

# %% [markdown]
# ### 15.3. Nihai model seçimi
# 
# Random Forest, Macro F1 (0,6682 ± 0,0053), AP (0,7717 ± 0,0039) ve ROC-AUC (0,7444) ortalamalarında ilk sırada yer aldı. Bu nedenle nihai model olarak seçildi. TF-IDF destekli lojistik regresyonla Macro F1 farkı sadece 0,24 yüzde puan. Bu fark tek başına istatistiksel üstünlük kanıtı sunmuyor.

# %% [markdown]
# ## 16. Bağımsız test
# 
# ### 16.1. Girdi uyumu
# 
# Seçilen modelin tüm eğitim verisine uyarlanmış kopyası kullanıldı. Tahminlerden sonra eşik ve model ayarları sabit tutuldu.

# %%
# Nihai modelin seçilmesi

nihai_model = en_iyi_modeller["Random Forest"]

# Test verisine özellik mühendisliği uygulanması

X_test_fe = ozellik_muhendisligi(X_test)

# Eğitimde kullanılan özelliklerin seçilmesi

X_test_model = X_test_fe[model_ozellikleri].copy()

# Veri bütünlüğü kontrolleri

assert X_train_model.columns.equals(
    X_test_model.columns
)

assert X_test_model.index.equals(y_test.index)

assert X_train_model.index.intersection(
    X_test_model.index
).empty

assert len(X_test_model) == len(y_test) and len(X_test_model) + len(X_train_model) == len(X)

print("=" * 60)
print("NİHAİ MODEL VE TEST VERİSİ KONTROLÜ")
print("=" * 60)

print("Seçilen model: Random Forest")

print("Eğitim veri boyutu:", X_train_model.shape)

print("Test veri boyutu:", X_test_model.shape)

print("Test hedef boyutu:", y_test.shape)

print(
    "Sütun uyumluluğu:",
    X_train_model.columns.equals(
        X_test_model.columns
    )
)

print(
    "Ortak gözlem sayısı:",
    len(
        X_train_model.index.intersection(
            X_test_model.index
        )
    )
)

print("\nNihai model parametreleri:")

print(nihai_model.named_steps["model"])

print("\nBütün kontroller başarıyla tamamlandı.")

# %% [markdown]
# ### 16.2. Sabit modelle tek tahmin

# %%
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    auc
)

# Nihai tahminlerin bir kez oluşturulması

test_olasiliklari = nihai_model.predict_proba(
    X_test_model
)

# Sınıf tahminleri

y_test_pred = nihai_model.classes_[
    np.argmax(test_olasiliklari, axis=1)
]

# Pozitif sınıf olasılıkları

pozitif_indeks = list(
    nihai_model.classes_
).index(1)

y_test_proba = test_olasiliklari[:, pozitif_indeks]

# Precision-Recall eğrisi

precision_test, recall_test, thresholds_test = (
    precision_recall_curve(
        y_test,
        y_test_proba
    )
)

# Nihai test sonuçları

test_sonuclari = {

    "Accuracy": accuracy_score(
        y_test, y_test_pred
    ),

    "Precision": precision_score(
        y_test, y_test_pred,
        zero_division=0
    ),

    "Recall": recall_score(
        y_test, y_test_pred,
        zero_division=0
    ),

    "F1": f1_score(
        y_test, y_test_pred,
        zero_division=0
    ),

    "Macro_F1": f1_score(
        y_test, y_test_pred,
        average="macro"
    ),

    "ROC_AUC": roc_auc_score(
        y_test, y_test_proba
    ),

    "Average_Precision": average_precision_score(
        y_test, y_test_proba
    ),

    "PR_AUC": auc(
        recall_test,
        precision_test
    )
}

test_sonuc_df = pd.DataFrame.from_dict(
    test_sonuclari,
    orient="index",
    columns=["Test Skoru"]
)

test_sonuc_df["Başarı (%)"] = (
    test_sonuc_df["Test Skoru"] * 100
)

print("=" * 65)
print("NİHAİ RANDOM FOREST TEST SONUÇLARI")
print("=" * 65)

display(test_sonuc_df.round(4))

print("\nSINIFLANDIRMA RAPORU")
print("=" * 65)

print(
    classification_report(
        y_test,
        y_test_pred,
        labels=[0, 1],
        target_names=[
            "Diğer Oyunlar",
            "Çok Olumlu"
        ],
        digits=4,
        zero_division=0
    )
)

# Tahminlerin kaydedilmesi

test_tahmin_df = pd.DataFrame({

    "Gercek_Sinif": y_test,

    "Tahmin_Edilen_Sinif": y_test_pred,

    "Pozitif_Olasilik": y_test_proba

}, index=y_test.index)

test_tahmin_df.to_csv(
    "ZeroX_Test_Tahminleri.csv",
    encoding="utf-8-sig"
)

test_sonuc_df.to_csv(
    "ZeroX_Nihai_Test_Sonuclari.csv",
    encoding="utf-8-sig"
)

print("\nTest sonuçları ve tahminler kaydedildi.")

# %%
# Çapraz doğrulama ve bağımsız test karşılaştırması

cv_test_karsilastirma = pd.DataFrame({

    "Çapraz Doğrulama": {

        metrik: nihai_cv_df.loc[
            "Random Forest", metrik
        ]

        for metrik in test_sonuclari
    },

    "Bağımsız Test": test_sonuclari

})

cv_test_karsilastirma["Fark (Yüzde Puan)"] = (

    cv_test_karsilastirma["Bağımsız Test"] -
    cv_test_karsilastirma["Çapraz Doğrulama"]

) * 100

print("=" * 65)
print("ÇAPRAZ DOĞRULAMA VE TEST KARŞILAŞTIRMASI")
print("=" * 65)

display(cv_test_karsilastirma.round(4))

print(
    "\nÇapraz doğrulama Macro F1:",
    round(
        nihai_cv_df.loc[
            "Random Forest", "Macro_F1"
        ], 4
    )
)

print(
    "Bağımsız test Macro F1:",
    round(test_sonuclari["Macro_F1"], 4)
)

print(
    "Macro F1 farkı:",
    round(
        cv_test_karsilastirma.loc[
            "Macro_F1", "Fark (Yüzde Puan)"
        ], 2
    ),
    "yüzde puan"
)

# %% [markdown]
# ### 16.3. Karışıklık matrisi

# %%
# Karmaşıklık matrisinin hesaplanması

cm = confusion_matrix(
    y_test,
    y_test_pred,
    labels=[0, 1]
)

# Satır bazında normalizasyon
cm_normalized = (
    cm / cm.sum(axis=1, keepdims=True)
) * 100

sinif_isimleri = [
    "Diğer Oyunlar",
    "Çok Olumlu"
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

# Gerçek gözlem sayıları

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    linewidths=2,
    linecolor="white",
    xticklabels=sinif_isimleri,
    yticklabels=sinif_isimleri,
    annot_kws={
        "size": 16,
        "weight": "bold"
    },
    ax=axes[0]
)

axes[0].set_title("Karmaşıklık Matrisi - Gözlem Sayıları")
axes[0].set_xlabel("Tahmin Edilen Sınıf")
axes[0].set_ylabel("Gerçek Sınıf")

# Yüzdelik karmaşıklık matrisi

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    vmin=0,
    vmax=100,
    cbar=False,
    linewidths=2,
    linecolor="white",
    xticklabels=sinif_isimleri,
    yticklabels=sinif_isimleri,
    annot_kws={
        "size": 16,
        "weight": "bold"
    },
    ax=axes[1]
)

axes[1].set_title("Normalize Edilmiş Karmaşıklık Matrisi (%)")
axes[1].set_xlabel("Tahmin Edilen Sınıf")
axes[1].set_ylabel("Gerçek Sınıf")

plt.tight_layout()

plt.savefig(
    "16_3_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Sayısal sonuçlar

tn, fp, fn, tp = cm.ravel()

print("=" * 55)
print("KARMAŞIKLIK MATRİSİ SONUÇLARI")
print("=" * 55)

print("True Negative (TN):", tn)
print("False Positive (FP):", fp)
print("False Negative (FN):", fn)
print("True Positive (TP):", tp)

print("\nToplam doğru tahmin:", tn + tp)
print("Toplam yanlış tahmin:", fp + fn)

print(f"\nDuyarlılık: %{tp / (tp + fn) * 100:.2f}")

print(f"Özgüllük: %{tn / (tn + fp) * 100:.2f}")

# %% [markdown]
# Model 1.430 gerçek negatif ve 2.698 gerçek pozitif tahmin yaptı. 1.266 yanlış pozitif ve 671 yanlış negatif var. Pozitif sınıfta duyarlılık %80,08 iken negatif sınıfta doğru tanıma oranı %53,04’te kaldı.

# %% [markdown]
# ### 16.4. ROC eğrisi

# %%
from sklearn.metrics import roc_curve

# ROC eğrisi değerleri

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    y_test_proba
)

roc_test_auc = roc_auc_score(
    y_test,
    y_test_proba
)

plt.figure(figsize=(9, 6))

plt.plot(
    fpr,
    tpr,
    color="#2A9D8F",
    linewidth=3,
    label=f"Random Forest (AUC = {roc_test_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="#E76F51",
    linewidth=2,
    label="Rastgele Sınıflandırma (AUC = 0.50)"
)

plt.fill_between(
    fpr,
    tpr,
    color="#2A9D8F",
    alpha=0.12
)

plt.xlabel("Yanlış Pozitif Oranı (FPR)")
plt.ylabel("Doğru Pozitif Oranı (TPR)")

plt.title(
    "Random Forest - ROC Eğrisi",
    pad=15
)

plt.xlim(0, 1)
plt.ylim(0, 1.03)

plt.legend(loc="lower right")
plt.grid(alpha=0.3)

sns.despine()
plt.tight_layout()

plt.savefig(
    "16_4_ROC_Curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"ROC-AUC: {roc_test_auc:.4f}")

# %% [markdown]
# ROC-AUC 0,7463. Model, rastgele seçilen bir pozitif ve bir negatif oyun çiftinde, eşitliklere yarım ağırlık verildiğinde yaklaşık %74,63 oranında pozitifi daha üst sıraya yerleştiriyor.

# %% [markdown]
# ### 16.5. Precision–Recall eğrisi

# %%
# Pozitif sınıf oranı

baseline_pr = y_test.mean()

ap_test = average_precision_score(
    y_test,
    y_test_proba
)

pr_auc_test = auc(
    recall_test,
    precision_test
)

plt.figure(figsize=(9, 6))

plt.plot(
    recall_test,
    precision_test,
    color="#457B9D",
    linewidth=2.5,
    label=(
        f"Random Forest\n"
        f"AP = {ap_test:.4f}\n"
        f"PR-AUC = {pr_auc_test:.4f}"
    )
)

plt.axhline(
    y=baseline_pr,
    color="#E76F51",
    linestyle="--",
    linewidth=2,
    label=f"Pozitif sınıf oranı = {baseline_pr:.4f}"
)

plt.fill_between(
    recall_test,
    precision_test,
    color="#457B9D",
    alpha=0.12
)

plt.xlabel("Recall (Duyarlılık)")
plt.ylabel("Precision (Kesinlik)")

plt.title(
    "Random Forest - Precision-Recall Eğrisi",
    pad=15
)

plt.xlim(0, 1)
plt.ylim(0, 1.03)

plt.legend(loc="lower left")
plt.grid(alpha=0.3)

sns.despine()
plt.tight_layout()

plt.savefig(
    "16_5_Precision_Recall_Curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"Average Precision: {ap_test:.4f}")
print(f"PR-AUC: {pr_auc_test:.4f}")
print(f"Pozitif sınıf oranı: {baseline_pr:.4f}")

# %% [markdown]
# Bağımsız testte AP 0,7790 ve trapez PR-AUC 0,7789 oldu. AP, testteki pozitif sınıf payının (%55,55) yaklaşık 22,35 yüzde puan üzerinde.

# %% [markdown]
# ### 16.6. Doğrulama ve test

# %%
# Çapraz doğrulama ve test karşılaştırması

cv_degerler = (
    cv_test_karsilastirma["Çapraz Doğrulama"] * 100
)

test_degerler = (
    cv_test_karsilastirma["Bağımsız Test"] * 100
)

etiketler = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Macro F1",
    "ROC-AUC",
    "AP",
    "PR-AUC"
]

x = np.arange(len(etiketler))
width = 0.36

fig, ax = plt.subplots(figsize=(16, 7))

bars1 = ax.bar(
    x - width / 2,
    cv_degerler,
    width,
    label="Çapraz Doğrulama",
    color="#457B9D"
)

bars2 = ax.bar(
    x + width / 2,
    test_degerler,
    width,
    label="Bağımsız Test",
    color="#2A9D8F"
)

ax.bar_label(
    bars1,
    fmt="%.2f",
    padding=3,
    fontsize=9,
    fontweight="bold"
)

ax.bar_label(
    bars2,
    fmt="%.2f",
    padding=3,
    fontsize=9,
    fontweight="bold"
)

ax.set_title(
    "Çapraz Doğrulama ve Bağımsız Test Performansları",
    pad=20
)

ax.set_ylabel("Performans (%)")
ax.set_xlabel("Performans Metrikleri")

ax.set_xticks(x)
ax.set_xticklabels(etiketler)

ax.set_ylim(0, 100)

ax.legend(loc="upper left")

ax.grid(axis="x", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "16_6_CV_Test_Karsilastirma.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# Test Macro F1 değeri %66,60 ile doğrulama ortalamasının 0,22 yüzde puan altında. Sekiz ölçütün her birinde mutlak fark 1 puandan az. Bu yakınlık, eğitim ile doğrulama arasındaki yüksek farkın göz ardı edilebileceği anlamına gelmiyor.

# %% [markdown]
# ## 17. Random Forest özellik önemleri
# 
# ### 17.1. Safsızlık azalmasına dayalı önem
# 
# Her özelliğin ağaçlardaki ağırlıklı safsızlık azalmasına katkısı hesaplandı. Çok sayıda bölünme noktası sunan özellikler bu ölçütte avantajlı olabilir.

# %%
# Eğitilmiş model ve ön işleme adımlarının alınması

rf_final = nihai_model.named_steps["model"]

preprocessor_final = nihai_model.named_steps["on_isleme"]

# Özellik isimlerinin çıkarılması

tur_isimleri = (
    preprocessor_final
    .named_transformers_["turler"]
    .named_steps["multi_hot"]
    .get_feature_names_out()
)

kategori_isimleri = (
    preprocessor_final
    .named_transformers_["kategoriler"]
    .named_steps["multi_hot"]
    .get_feature_names_out()
)

# Özellik listelerinin oluşturulması

ozellik_isimleri = (
    list(sayisal_ozellikler)
    + list(ikili_ozellikler)
    + ["Genre: " + str(x) for x in tur_isimleri]
    + ["Category: " + str(x) for x in kategori_isimleri]
)

# Özellik grupları

ozellik_gruplari = (
    ["Sayısal"] * len(sayisal_ozellikler)
    + ["İkili"] * len(ikili_ozellikler)
    + ["Oyun Türü"] * len(tur_isimleri)
    + ["Kategori"] * len(kategori_isimleri)
)

# Random Forest önem değerleri

onem_degerleri = rf_final.feature_importances_

# Boyut kontrolü

assert len(ozellik_isimleri) == len(onem_degerleri)

assert np.isclose(onem_degerleri.sum(), 1.0)

# Sonuç tablosu

feature_importance_df = pd.DataFrame({

    "Özellik": ozellik_isimleri,

    "Özellik Grubu": ozellik_gruplari,

    "Önem Değeri": onem_degerleri,

    "Önem (%)": onem_degerleri * 100

})

feature_importance_df = (
    feature_importance_df
    .sort_values("Önem Değeri", ascending=False)
    .reset_index(drop=True)
)

print("=" * 65)
print("RANDOM FOREST ÖZELLİK ÖNEM ANALİZİ")
print("=" * 65)

print("Toplam özellik sayısı:", len(ozellik_isimleri))

print(
    "Toplam önem değeri:",
    round(onem_degerleri.sum(), 4)
)

print(
    "İlk 10 özelliğin toplam önemi: %",
    round(
        feature_importance_df.head(10)["Önem (%)"].sum(),
        2
    )
)

print(
    "İlk 20 özelliğin toplam önemi: %",
    round(
        feature_importance_df.head(20)["Önem (%)"].sum(),
        2
    )
)

print("\nEn önemli 20 özellik:")

display(
    feature_importance_df.head(20).round(5)
)

# Sonuçların kaydedilmesi

feature_importance_df.to_csv(
    "ZeroX_Feature_Importance.csv",
    index=False,
    encoding="utf-8-sig"
)

# %% [markdown]
# ### 17.2. İlk 20 özellik

# %%
from matplotlib.patches import Patch

# En önemli 20 özellik

top20 = feature_importance_df.head(20).copy()

top20 = top20.sort_values("Önem (%)")

# Özellik gruplarına göre renkler

grup_renkleri = {
    "Sayısal": "#457B9D",
    "İkili": "#E9A23B",
    "Oyun Türü": "#2A9D8F",
    "Kategori": "#8E6BB0"
}

bar_renkleri = [
    grup_renkleri[grup]
    for grup in top20["Özellik Grubu"]
]

fig, ax = plt.subplots(figsize=(13, 9))

bars = ax.barh(
    top20["Özellik"],
    top20["Önem (%)"],
    color=bar_renkleri,
    height=0.7
)

for bar in bars:

    deger = bar.get_width()

    ax.text(
        deger + 0.1,
        bar.get_y() + bar.get_height() / 2,
        f"%{deger:.2f}",
        va="center",
        fontsize=10,
        fontweight="bold"
    )

ax.set_title(
    "Random Forest Modelinde En Önemli 20 Özellik",
    pad=20
)

ax.set_xlabel("Özellik Önem Değeri (%)")
ax.set_ylabel("Özellikler")

ax.set_xlim(
    0,
    top20["Önem (%)"].max() * 1.20
)

legend_elements = [
    Patch(facecolor=renk, label=grup)
    for grup, renk in grup_renkleri.items()
]

ax.legend(
    handles=legend_elements,
    loc="lower right",
    title="Özellik Grubu"
)

ax.grid(axis="y", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "17_2_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# İlk 10 özellik toplam önemin %55,06’sını oluşturdu. Çıkış yılı (%8,87) ve açıklama uzunluğu (%7,61) ilk iki sıradaydı. Fiyat ve logaritmik fiyat aynı bilgiden türetildiği için ayrı etkiler olarak yorumlanmamalıdır.

# %% [markdown]
# ### 17.3. Özellik grupları

# %%
# Grup bazlı önem analizi

grup_onem_df = (
    feature_importance_df
    .groupby("Özellik Grubu")
    .agg(
        Ozellik_Sayisi=("Özellik", "count"),
        Toplam_Onem=("Önem (%)", "sum"),
        Ortalama_Onem=("Önem (%)", "mean")
    )
    .sort_values("Toplam_Onem", ascending=False)
)

print("=" * 60)
print("ÖZELLİK GRUPLARININ ÖNEM ANALİZİ")
print("=" * 60)

display(grup_onem_df.round(4))

# Grafik oluşturulması

fig, ax = plt.subplots(figsize=(10, 6))

renkler = [
    grup_renkleri[grup]
    for grup in grup_onem_df.index
]

bars = ax.bar(
    grup_onem_df.index,
    grup_onem_df["Toplam_Onem"],
    color=renkler,
    width=0.60
)

for bar in bars:

    deger = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        deger + 1,
        f"%{deger:.2f}",
        ha="center",
        fontweight="bold",
        fontsize=12
    )

ax.set_title(
    "Özellik Gruplarının Toplam Önem Değerleri",
    pad=20
)

ax.set_xlabel("Özellik Grupları")
ax.set_ylabel("Toplam Önem (%)")

ax.set_ylim(
    0,
    grup_onem_df["Toplam_Onem"].max() * 1.20
)

ax.grid(axis="x", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "17_3_Grup_Onem_Analizi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# ### 17.4. Özellik öneminin yorumu
# 
# 12 sayısal özelliğin toplam payı %57,13 oldu. Kategoriler %23,95, türler %13,30 ve ikili değişkenler %5,62 pay aldı. Grup büyüklükleri farklıdır. Bu değerler ilişkinin yönünü veya nedenselliği göstermez.

# %% [markdown]
# ## 18. Hata analizi
# 
# ### 18.1. Hata türleri
# 
# Bu bölüm kayıtlı test tahminlerinin betimsel incelemesidir. Hatalardan hareketle model yeniden seçilmedi.

# %%
# Hata analizi için veri setinin hazırlanması

hata_df = X_test_model.copy()

hata_df["Gercek_Sinif"] = y_test

hata_df["Tahmin"] = y_test_pred

hata_df["Pozitif_Olasilik"] = y_test_proba

hata_df["Hata"] = (
    hata_df["Gercek_Sinif"] != hata_df["Tahmin"]
).astype(int)

# Tahmin gruplarının oluşturulması

kosullar = [

    (hata_df["Gercek_Sinif"] == 0) &
    (hata_df["Tahmin"] == 0),

    (hata_df["Gercek_Sinif"] == 0) &
    (hata_df["Tahmin"] == 1),

    (hata_df["Gercek_Sinif"] == 1) &
    (hata_df["Tahmin"] == 0),

    (hata_df["Gercek_Sinif"] == 1) &
    (hata_df["Tahmin"] == 1)
]

etiketler = [
    "TN",
    "FP",
    "FN",
    "TP"
]

hata_df["Tahmin_Turu"] = np.select(
    kosullar,
    etiketler,
    default="Bilinmiyor"
)

print("=" * 60)
print("HATA ANALİZİ GENEL SONUÇLARI")
print("=" * 60)

print("Toplam oyun sayısı:", len(hata_df))

print(
    "Doğru tahmin sayısı:",
    (hata_df["Hata"] == 0).sum()
)

print(
    "Yanlış tahmin sayısı:",
    hata_df["Hata"].sum()
)

print(
    f"Genel hata oranı: "
    f"%{hata_df['Hata'].mean() * 100:.2f}"
)

print("\nTahmin türlerinin dağılımı:")

display(
    hata_df["Tahmin_Turu"]
    .value_counts()
    .to_frame("Oyun Sayısı")
)

# Tahmin türlerine göre özellik ortalamaları

hata_ozet = hata_df.groupby("Tahmin_Turu")[
    [
        "Price",
        "Release_Year",
        "Language_Count",
        "Achievements",
        "Description_Length",
        "Genre_Count",
        "Category_Count"
    ]
].mean()

print("\nTahmin Türlerine Göre Özellik Ortalamaları")

display(hata_ozet.round(2))

# %% [markdown]
# 1.937 hatanın 1.266’sı yanlış pozitifti. Yanlış pozitif grupta ortalama fiyat 7,19 dolar, yanlış negatif grupta 5,07 dolardı. Bu fark fiyatın hataya neden olduğunu göstermiyor.

# %% [markdown]
# ### 18.2. Fiyat grupları

# %%
# Fiyat gruplarının oluşturulması

fiyat_etiketleri = [
    "Ücretsiz",
    "0-5 $",
    "5-10 $",
    "10-20 $",
    "20-40 $",
    "40+ $"
]

hata_df["Fiyat_Grubu"] = pd.cut(
    hata_df["Price"],
    bins=[-np.inf, 0, 5, 10, 20, 40, np.inf],
    labels=fiyat_etiketleri,
    right=True
)

# Fiyat gruplarına göre hata oranları

fiyat_hata = hata_df.groupby(
    "Fiyat_Grubu",
    observed=True
).agg(
    Oyun_Sayisi=("Hata", "size"),
    Hatali_Tahmin=("Hata", "sum"),
    Hata_Orani=("Hata", "mean")
)

fiyat_hata["Hata_Orani"] *= 100

genel_hata = hata_df["Hata"].mean() * 100

print("FİYAT GRUPLARINA GÖRE HATA ANALİZİ")

display(fiyat_hata.round(2))

# Görselleştirme

fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.bar(
    fiyat_hata.index.astype(str),
    fiyat_hata["Hata_Orani"],
    color=sns.color_palette(
        "crest",
        len(fiyat_hata)
    ),
    width=0.65
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=4,
    fontweight="bold"
)

ax.axhline(
    genel_hata,
    color="#E76F51",
    linestyle="--",
    linewidth=2,
    label=f"Genel Hata Oranı: %{genel_hata:.2f}"
)

ax.set_title(
    "Fiyat Gruplarına Göre Model Hata Oranları",
    pad=20
)

ax.set_xlabel("Fiyat Aralığı (USD)")
ax.set_ylabel("Hata Oranı (%)")

ax.set_ylim(
    0,
    fiyat_hata["Hata_Orani"].max() * 1.30
)

ax.legend()
ax.grid(axis="x", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "18_2_Fiyat_Hata_Analizi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# Hata oranı 5–10 dolar grubunda %31,24 ile en düşüktü. 40 dolar üzerindeki grupta %48,28’e çıktı. Son grupta yalnızca 29 oyundan 14’ü yanlış sınıflandırıldığı için bu oran belirsizdir.

# %% [markdown]
# ### 18.3. Çıkış yılı

# %%
# Çıkış yılına göre hata analizi

yil_hata = hata_df.groupby(
    "Release_Year"
).agg(

    Oyun_Sayisi=("Hata", "size"),

    Hatali_Tahmin=("Hata", "sum"),

    Hata_Orani=("Hata", "mean")
)

yil_hata["Hata_Orani"] *= 100

print("ÇIKIŞ YILLARINA GÖRE HATA ANALİZİ")

display(yil_hata.round(2))

# En az 30 gözlem içeren yıllar

yil_hata_grafik = yil_hata[
    yil_hata["Oyun_Sayisi"] >= 30
].copy()

fig, ax = plt.subplots(figsize=(13, 6))

ax.plot(

    yil_hata_grafik.index,

    yil_hata_grafik["Hata_Orani"],

    color="#457B9D",

    linewidth=2.5,

    marker="o",

    markersize=7,

    label="Yıllık Hata Oranı"
)

ax.axhline(

    genel_hata,

    color="#E76F51",

    linestyle="--",

    linewidth=2,

    label=f"Genel Hata Oranı: %{genel_hata:.2f}"
)

ax.fill_between(

    yil_hata_grafik.index.to_numpy(),

    yil_hata_grafik["Hata_Orani"].to_numpy(),

    color="#457B9D",

    alpha=0.12
)

ax.set_title(
    "Oyunların Çıkış Yıllarına Göre Model Hata Oranları",
    pad=20
)

ax.set_xlabel("Çıkış Yılı")
ax.set_ylabel("Hata Oranı (%)")

ax.set_xticks(yil_hata_grafik.index)

plt.xticks(rotation=45)

ax.set_ylim(
    0,
    yil_hata_grafik["Hata_Orani"].max() * 1.25
)

ax.legend()
ax.grid(alpha=0.3)

sns.despine()
plt.tight_layout()

plt.savefig(
    "18_3_Yil_Hata_Analizi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# En az 30 gözlem içeren yıllarda hata oranı 2013’te %26,04 ile 2012’de %40,32 arasında değişti. Son iki geniş grupta 2024 için %27,96 ve 2025 için %27,15 bulundu.

# %% [markdown]
# ### 18.4. Tahmin güveni

# %%
# Tahmin edilen sınıfa ait güven skorunun hesaplanması

hata_df["Guven_Skoru"] = np.where(
    hata_df["Tahmin"] == 1,
    hata_df["Pozitif_Olasilik"],
    1 - hata_df["Pozitif_Olasilik"]
)

# Yanlış tahminlerin seçilmesi

yanlis_tahminler = hata_df[
    hata_df["Hata"] == 1
].copy()

# Güven skoruna göre sıralama

yuksek_guven_hatalari = yanlis_tahminler.sort_values(
    "Guven_Skoru",
    ascending=False
)

print("=" * 65)
print("YÜKSEK GÜVEN SKORUNA SAHİP HATALI TAHMİNLER")
print("=" * 65)

print("Toplam hatalı tahmin:", len(yanlis_tahminler))

print(
    "En yüksek hatalı tahmin güven skoru:",
    round(yuksek_guven_hatalari["Guven_Skoru"].max(), 4)
)

print(
    "Ortalama hatalı tahmin güven skoru:",
    round(yuksek_guven_hatalari["Guven_Skoru"].mean(), 4)
)

print("\nGüven seviyelerine göre hatalı tahmin sayıları:")

for esik in [0.60, 0.70, 0.80, 0.90, 0.95]:

    sayi = (
        yanlis_tahminler["Guven_Skoru"] >= esik
    ).sum()

    print(
        f"%{esik * 100:.0f} ve üzeri güven: "
        f"{sayi} hatalı tahmin"
    )

print("\nEn yüksek güven skoruna sahip 10 yanlış tahmin:")

display(
    yuksek_guven_hatalari[
        [
            "Gercek_Sinif",
            "Tahmin",
            "Tahmin_Turu",
            "Guven_Skoru",
            "Price",
            "Release_Year",
            "Language_Count",
            "Achievements",
            "Description_Length"
        ]
    ].head(10).round(4)
)

# %%
# Güven aralıklarının oluşturulması

hata_df["Guven_Grubu"] = pd.cut(

    hata_df["Guven_Skoru"],

    bins=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],

    labels=[
        "%50-60",
        "%60-70",
        "%70-80",
        "%80-90",
        "%90-100"
    ],

    include_lowest=True
)

# Güven gruplarına göre hata analizi

guven_analiz = hata_df.groupby(
    "Guven_Grubu",
    observed=True
).agg(

    Oyun_Sayisi=("Hata", "size"),

    Hatali_Tahmin=("Hata", "sum"),

    Hata_Orani=("Hata", "mean"),

    Ortalama_Guven=("Guven_Skoru", "mean")

)

guven_analiz["Hata_Orani"] *= 100
guven_analiz["Ortalama_Guven"] *= 100

guven_analiz["Dogruluk_Orani"] = (
    100 - guven_analiz["Hata_Orani"]
)

print("GÜVEN SKORLARINA GÖRE PERFORMANS ANALİZİ")

display(guven_analiz.round(2))

# Görselleştirme

fig, ax = plt.subplots(figsize=(11, 6))

bars = ax.bar(
    guven_analiz.index.astype(str),
    guven_analiz["Hata_Orani"],
    color=sns.color_palette(
        "crest",
        len(guven_analiz)
    ),
    width=0.65
)

for bar in bars:

    deger = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        deger + 0.8,
        f"%{deger:.2f}",
        ha="center",
        fontweight="bold",
        fontsize=11
    )

ax.axhline(
    genel_hata,
    color="#E76F51",
    linestyle="--",
    linewidth=2,
    label=f"Genel Hata Oranı: %{genel_hata:.2f}"
)

ax.set_title(
    "Tahmin Güven Skorlarına Göre Hata Oranları",
    pad=20
)

ax.set_xlabel("Tahmin Güven Aralığı")
ax.set_ylabel("Hata Oranı (%)")

ax.set_ylim(
    0,
    max(guven_analiz["Hata_Orani"].max(),
        genel_hata) * 1.30
)

ax.legend()

ax.grid(axis="x", visible=False)

sns.despine()
plt.tight_layout()

plt.savefig(
    "18_4_Guven_Hata_Analizi.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Hata analizi sonuçlarının kaydedilmesi

hata_df.to_csv(
    "ZeroX_Hata_Analizi.csv",
    encoding="utf-8-sig"
)

print("Hata analizi sonuçları kaydedildi.")

# %% [markdown]
# ### 18.5. Hata örüntüleri
# 
# %50–60 güven aralığında 2.323 oyunun 1.035’i yanlış sınıflandırıldı (%44,55). En yüksek aralıkta 67 oyundan 4’ü hatalıydı (%5,97). En yüksek hatalı skor 0,9429 oldu. Güven arttıkça gözlenen hata azaldı. Bu gruplama olasılık kalibrasyonunu doğrulamaz.

# %% [markdown]
# ## 19. Sınırlılıklar ve etik
# 
# **Kapsam.** 50 yorum eşiği ham verinin yaklaşık %81’ini dışarıda bırakıyor. Sonuçlar az yorum almış yeni oyunlara veya başka mağazalara doğrudan genellenemez. %80 sınırına yakın oyunların etiketleri birkaç yeni yorumla değişebilir.
# 
# **Zaman ve ölçüm.** Fiyat, açıklama, dil ve platform desteği çıkıştan sonra değişebilir. Rastgele bölme gelecekteki oyunları taklit etmez. Yayın öncesi tahmin için tarihli mağaza görüntüleri ve kronolojik test gerekir. Veri kaynağının sürümü ve yeniden dağıtım koşulları paylaşım öncesinde kontrol edilmelidir.
# 
# **Olası sızıntı.** Categories alanındaki “Steam Trading Cards” etiketi, oyun Valve’ın belirlediği bir güven eşiğine ulaştıktan sonra açılabildiği için yayın sonrası bilgi taşıyabilir. Bu etiket modelde kullanılmıştır ve ilk 20 özellik arasındadır; sonuçlar bu nedenle iyimser olabilir.
# 
# **Etik.** Model bireysel oyuncu bilgilerini kullanmıyor. Yaş sınırı oyuna ait bir mağaza alanıdır. Hatalar özellikle negatif sınıfta yüksek olduğundan bu skorlar geliştiriciler hakkında otomatik karar vermek için kullanılmamalıdır. Fiyat ve yıl analizi demografik adalet testi yerine geçmez.
# 
# ## 20. Sonuç ve araştırma sorusunun yanıtı
# 
# **Mağaza bilgileri, yeterli sayıda yorum almış Steam oyunlarının %80 olumlu yorum eşiğine ulaşıp ulaşmadığını kısmen öngörebiliyor.** Seçilen model 6.065 test oyununun 4.128’ini doğru sınıflandırdı. 3.369 çok olumlu oyundan 2.698’ini yakaladı. Buna karşılık 2.696 diğer oyunun 1.266’sını hatalı biçimde çok olumlu sınıfına atadı.
# 
# | Ölçüt | Beş kat ortalaması | Bağımsız test | Dummy (test) |
# |---|---:|---:|---:|
# | Doğruluk | %68,26 | %68,06 | %55,55 |
# | Macro F1 | %66,82 | %66,60 | %35,71 |
# | ROC-AUC | 0,7444 | 0,7463 | 0,5000 |
# | AP | 0,7717 | 0,7790 | 0,5555 |
# | PR-AUC (trapez) | 0,7716 | 0,7789 | 0,7778 |
# 
# Dummy test değerleri, testteki sınıf sayılarından (3.369 / 6.065) doğrudan hesaplanmıştır. Önerideki iki hedef, PR-AUC için AP esas alındığında karşılandı; trapez değerinin neden kullanılmadığı 15. bölümde açıklanmıştır. Eğitim verisindeki ek deneyde ANOVA F ile 40 öznitelik seçmek lojistik regresyon ve karar ağacını biraz iyileştirdi, Random Forest ve Extra Trees sonuçlarını ise düşürdü. Gelecek çalışmalarda çıkış tarihine göre ayrılmış yeni bir örneklemde, farklı yorum eşiklerinin ve daha sınırlı ağaç derinliklerinin etkisi incelenebilir.
# 
# ## Kaynakça
# 
# [1] Fronkon Games, “Steam Games Dataset,” Kaggle. [Çevrimiçi]. [Veri seti](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset).
# 
# [2] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
# 
# [3] T. Saito and M. Rehmsmeier, “The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,” *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, 2015.

# %% [markdown]
# ## Ek deney ve son karşılaştırma
# 
# Bu çalışma ilk test sonucu kaydedildikten sonra yeni değerlendirme ölçütlerini incelemek amacıyla eklendi. İlk test kümesi yeniden puanlanmaz. Ek adaylar yalnızca eğitim verisinde karşılaştırılır. Orijinal Random Forest seçimi korunur.
# 
# **Öznitelik seçimi.** Sabit sütunları çıkardıktan sonra her katın eğitim bölümünde tek değişkenli ANOVA F istatistiğiyle en yüksek puanlı 40 sütun seçilir. Bu yöntem hesaplama maliyeti düşük bir filtre sağlar. 40 sayısı 113 sütunlu referansın yaklaşık üçte birini koruyan önceden belirlenmiş bir deneme değeridir. Özellik etkileşimleri tek tek yapılan sıralamada gözden kaçabilir. Etiketler ve gerçek sütun sayıları kat bazında kaydedilir.
# 
# **Protokol.** Önceki ayarlar sabit tutularak bölümlerdeki aynı tohum ve beş kat uygulanır. İkinci topluluk modeli Extra Trees için 13.7’de seçilen ayarlar kullanıldı. Birincil ölçüt Macro F1, diğer ölçütler ROC-AUC, AP ve trapez PR-AUC’dir. Süre her katta ön işleme dahil ortalama eğitim süresidir. Tümü, seçime girmeden kullanılan ortak model girdilerini ifade eder. Dummy model girdileri dikkate almaz. Ortak ön işleme önceki denemelerle aynıdır.
# 
# 
# **Ek deneyin yorumu**  
# 40 öznitelikle lojistik regresyonun Macro F1 değeri %64,48’den %64,51’e, karar ağacınınki %62,81’den %63,26’ya çıktı. Random Forest %66,82’den %65,00’a, Extra Trees %65,81’den %64,12’ye geriledi. Beş katın hepsinde seçilen 38 ortak öznitelik bulunuyor. Katlarda 112–113 sütun oluşması, kategori sözlüklerinin her defasında ilgili eğitim bölümüyle oluşturulmasından kaynaklanabilir.

# %%
# ZeroX • Sonuçları kaydedilmiş test değerlendirmesinden sonra yapılan ek çalışma
# Tamamlanmış Notebook oturumunda çalıştırılır. Test kümesini kullanmaz.
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import cross_validate
from IPython.display import display, Markdown

ortak = {k:genis_metrikler[k] for k in ['Macro_F1','ROC_AUC','Average_Precision','PR_AUC']}
yollar = dict(pr_modeller)
yollar['LR + TF-IDF'] = tfidf_pipeline
# Sabit sütunlar ANOVA öncesinde, yalnızca ilgili katın eğitim verisinden çıkarılır.
for ad in ["Logistic Regression", "Decision Tree", "Random Forest", "Extra Trees"]:
    yollar[ad+" · F40"] = Pipeline([
        ("on_isleme", clone(on_isleme)),
        ("degisken", VarianceThreshold()),
        ("secim", SelectKBest(f_classif, k=40)),
        ("model", clone(yollar[ad].named_steps['model']))
    ])

def etiketler(ct):
    isim = list(sayisal_ozellikler) + list(ikili_ozellikler)
    for key, prefix in [('turler','Tür'),('kategoriler','Kategori')]:
        v=ct.named_transformers_[key].named_steps['multi_hot']
        isim.extend(f'{prefix} · {x}' for x in v.get_feature_names_out())
    return np.array(isim)

satirlar, secimler, detay = [], [], []
for ad, yol in yollar.items():
    print(f"{ad} değerlendiriliyor…", flush=True)
    veri = X_train_tfidf if ad == 'LR + TF-IDF' else X_train_model
    cv_ek = cross_validate(clone(yol), veri, y_train, cv=cv, scoring=ortak,
                 return_train_score=True, return_estimator=True, n_jobs=1, error_score="raise")
    boyut = []
    for j, p in enumerate(cv_ek["estimator"],1):
        if "secim" in p.named_steps:
            isim = etiketler(p.named_steps["on_isleme"])
            secilen = isim[p.named_steps["degisken"].get_support()][p.named_steps["secim"].get_support()]
            secimler.extend((ad,j,k) for k in secilen)
            boyut.append(len(secilen))
        else:
            boyut.append(p.named_steps['model'].n_features_in_)
        detay.append(dict(Model=ad, Kat=j, Boyut=boyut[-1], Sure_sn=cv_ek['fit_time'][j-1],
                          **{k:cv_ek['test_'+k][j-1] for k in ortak}))
    yol_adi = "ANOVA F" if "F40" in ad else ("Tümü + metin" if ad=="LR + TF-IDF" else "Tümü")
    b = str(min(boyut)) if len(set(boyut))==1 else f"{min(boyut)}–{max(boyut)}"
    satir = {"Üye":"Hüseyin KABA","Model":ad,"Öznitelik yolu":yol_adi,"Sayı":b,
             "Eğitim sn/kat":round(cv_ek['fit_time'].mean(),2),
             "Eğitim−ÇD (puan)":round(100*(cv_ek['train_Macro_F1']-cv_ek['test_Macro_F1']).mean(),2)}
    for k in ortak:
        skor = cv_ek['test_'+k]
        satir[k+' ÇD'] = f"{skor.mean():.4f} ± {skor.std(ddof=1):.4f}"
        satir[k+' Test'] = f"{test_sonuclari[k]:.4f}" if ad=="Random Forest" else '—'
    satirlar.append(satir)
    del cv_ek
    pd.DataFrame(detay).to_csv("ZeroX_Ek_Katlar.csv",index=False,encoding="utf-8-sig")

secim_df=pd.DataFrame(secimler,columns=["Model","Kat","Öznitelik"])
secim_df.to_csv("ZeroX_Secilenler.csv",index=False,encoding="utf-8-sig")
print("Katlarda seçim sıklığı (5 üzerinden)")
display(secim_df[secim_df.Model=="Logistic Regression · F40"]["Öznitelik"].value_counts().to_frame("Kat sayısı"))
tablo = pd.DataFrame(satirlar).set_index('Model')
ortalamalar = pd.DataFrame(detay).groupby("Model")[list(ortak)].mean()
for k in ortak:
    kazanan = ortalamalar[k].idxmax()
    tablo.loc[kazanan,k+" ÇD"] = "★ " + tablo.loc[kazanan,k+" ÇD"]
tablo.to_csv("ZeroX_Ekip_Karsilastirma.csv",encoding="utf-8-sig")
display(tablo)
kazanan = ortalamalar.Macro_F1.idxmax()
fark = 100*(ortalamalar.loc[kazanan,"Macro_F1"]-ortalamalar.loc["Dummy Classifier","Macro_F1"])
display(Markdown(f"""Birincil ölçütte **{kazanan}** modeli, kukla modeli {fark:.2f} yüzde puan geçti.
Bu adayda eğitim ve doğrulama Macro F1 farkı {tablo.loc[kazanan,'Eğitim−ÇD (puan)']:.2f} yüzde puandır.
Trapez PR-AUC sabit skorlu kuklada doğrusal interpolasyondan etkilenir, bu nedenle AP de verilmiştir.
Test sütunları ilk çalışmanın sabit Random Forest sonuçlarını korur ve sonradan eklenen deneyler yalnızca eğitim verisini kullanır."""))

