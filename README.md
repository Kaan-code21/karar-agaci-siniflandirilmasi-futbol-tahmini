# Futbol Maç Sonucu Tahmini

## Karar Ağacı Sınıflandırma ile Futbol Analizi

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Decision%20Tree-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Aray%C3%BCz%C3%BC-red)
![License](https://img.shields.io/badge/License-Educational-green)

Bu proje, maç istatistikleri ve lig bilgilerini kullanarak ev sahibinin maç sonucunu kazanıp kazanamayacağını **Karar Ağacı** algoritmasıyla tahmin eder.

> **Veri Seti Türü:** Gerçekçi sentetik veri seti
>
> **Problem Türü:** Gözetimli ikili sınıflandırma
> **Notebook:** [notebooks/karar_agaci_futbol.ipynb](notebooks/karar_agaci_futbol.ipynb)

---

## Proje Amacı

Ev sahibinin maçın sonucunu tahmin etmek için aşağıdaki özellikler kullanılır:

- Ev sahibi ve deplasman şutları
- İsabetli şutlar
- Topla oynama yüzdesi
- Kornerler
- Fauller
- Sarı kartlar
- Lig
- Maç zamanı
- Hava durumu

Tahmin edilen hedef sınıflar:

- `Ev Sahibi Kazanır`
- `Ev Sahibi Kazanamaz`

## Veri Seti

| Bilgi | Açıklama |
|---|---|
| Dosya | [data/football_matches.csv](data/football_matches.csv) |
| Boyut | 400 satır, 15 sütun |
| Sayısal Özellik | 11 |
| Kategorik Özellik | 3 |
| Hedef Değişken | `Result` |
| Eksik Değer | Sayısal ve kategorik sütunlarda bulunur |

Veri seti, `scripts/generate_football_data.py` betiği ile tekrarlanabilir biçimde üretilmiştir. Sentetik veri olduğu için gerçek lig tahminlerinde güvenilir kabul edilmemelidir.

## Ön İşleme

Veri sızıntısını önlemek için eğitim/test ayrımı ön işleme adımlarından önce yapılmıştır.

```text
Ham Veri
   |
   +-- Sayısal veriler
   |      +-- Eğitim verisinden medyan ile eksik değer doldurma
   |      +-- StandardScaler
   |
   +-- Kategorik veriler
          +-- Eğitim verisinden mod ile eksik değer doldurma
          +-- OneHotEncoder
```

Tüm işlemler `ColumnTransformer` ve `Pipeline` içinde uygulanmıştır.

## Keşifçi Veri Analizi

### Sınıf Dağılımı

![Sınıf Dağılımı](plots/01_sinif_dagilimi.png)

Veri setindeki iki hedef sınıf dengeli olmayan, fakat yakın sayıda örnek içermektedir.

### Eksik Değerler

![Eksik Değerler](plots/02_eksik_veriler.png)

Sayısal ve kategorik değişkenlerde az sayıda eksik değer bulunur. Eksik değerler yalnızca eğitim verisinden öğrenilen değerlerle doldurulur.

### Korelasyon Analizi

![Korelasyon Isı Haritası](plots/03_korelasyon.png)

Isı haritası sayısal özellikler arasındaki doğrusal ilişkileri gösterir.

### Değişken Dağılımları

![Değişken Dağılımları](plots/04_dagilimlar.png)

Ev sahibi isabetli şut ve topla oynama dağılımları hedef sınıflara göre karşılaştırılmıştır.

## Model Eğitimi

| Parametre | Değer |
|---|---|
| Algoritma | Decision Tree Classifier |
| Eğitim/Test | 320 / 80 |
| Ayırma Yöntemi | `train_test_split` |
| Katlı Doğrulama | 5-Fold GridSearchCV |
| Optimizasyon | Weighted F1 |
| Random State | 42 |

GridSearchCV ile aşağıdaki parametreler araştırılmıştır:

- `criterion`: gini / entropy
- `max_depth`: 3 / 4 / 5 / 6 / 8 / sınırsız
- `min_samples_split`: 2 / 4 / 6 / 8
- `min_samples_leaf`: 1 / 2 / 3 / 4

## Model Değerlendirme

### Performans

| Metrik | Değer |
|---|---:|
| En İyi 5-Fold Weighted F1 | 0.6425 |
| Test Accuracy | 0.5000 |
| Test Weighted F1 | 0.4934 |

### En İyi Model Parametreleri

```text
criterion          = entropy
max_depth          = 4
min_samples_split  = 4
min_samples_leaf   = 1
```

### Sınıf Bazlı Sonuçlar

| Sınıf | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Ev Sahibi Kazanamaz | 0.46 | 0.64 | 0.53 | 36 |
| Ev Sahibi Kazanır | 0.57 | 0.39 | 0.46 | 44 |

### Karmaşıklık Matrisi

![Karmaşıklık Matrisi](plots/05_karmasiklik_matrisi.png)

### Karar Ağacı Görselleştirmesi

![Karar Ağacı](plots/06_karar_agaci.png)

### Sonuç Yorumu

- Model test verisinde `%50` accuracy elde etmiştir.
- Ev Sahibi Kazanamaz sınıfında recall daha yüksek; model bu sınıfı daha kolay yakalamıştır.
- Ev Sahibi Kazanır sınıfında precision daha yüksek, fakat recall düşüktür.
- Weighted F1 değeri `0.4934` olduğundan performans sınırlıdır.
- Sentetik veri, gerçek lig maçlarının karmaşıklığını tam yansıtmadığı için sonuçlar gerçek tahminler olarak güvenilir değildir.

## Ekranlar

| Proje Genel Bakış | Veri Seti ve EDA |
|---|---|
| Eğitilmiş modelin amacı ve metrik özeti | Veri önizleme, eksik değerler ve grafikler |

| Model Sonuçları | Özellik Analizi |
|---|---|
| Confusion matrix, metrikler ve karar ağacı | Özellik önem sıralaması |

| Maç Sonucu Tahmini |
|---|
| Kullanıcıdan maç istatistiklerini alır, tahmin sonucu ve iki sınıfın olasılıklarını gösterir |

## Kurulum

```powershell
cd "C:\Users\Furkan\OneDrive\Desktop\Futbol-Tahmini"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

## Çalıştırma

### Jupyter Notebook

```powershell
py -m jupyter notebook notebooks\karar_agaci_futbol.ipynb
```

### Bağımsız Model Eğitimi

```powershell
py src\decision_tree.py
```

### Streamlit Arayüzü

```powershell
py -m streamlit run app.py
```

Arayüz: `http://localhost:8501`

## Model Dosyası

Eğitilmiş model:

- [models/football_decision_tree.joblib](models/football_decision_tree.joblib)

## Proje Dosyaları

```text
data/
  football_matches.csv
models/
  football_decision_tree.joblib
notebooks/
  karar_agaci_futbol.ipynb
plots/
  01_sinif_dagilimi.png
  02_eksik_veriler.png
  03_korelasyon.png
  04_dagilimlar.png
  05_karmasiklik_matrisi.png
  06_karar_agaci.png
scripts/
  generate_football_data.py
src/
  decision_tree.py
app.py
requirements.txt
README.md
```
