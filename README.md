# Banka Pazarlama Kampanyası Yanıt Tahmini

Bu proje, bankacılık sektöründeki doğrudan pazarlama kampanyalarını veri odaklı biçimde optimize etmek için geliştirilmiş uçtan uca bir makine öğrenmesi çalışmasıdır. Amaç, bir banka müşterisinin vadeli mevduat teklifine olumlu yanıt verme olasılığını müşteri aranmadan önce tahmin etmek ve çağrı merkezi kaynaklarının yüksek potansiyelli müşterilere yönlendirilmesini sağlamaktır.

Proje; veri inceleme, eksik ve aykırı değer analizi, veri ön işleme, öznitelik mühendisliği, öznitelik seçimi, train-validation-test ayrımı, üç modelin karşılaştırılması, çapraz doğrulama, hiperparametre optimizasyonu, bağımsız test değerlendirmesi ve model açıklanabilirliği adımlarını içerir.

## İş problemi

Banka kampanyalarında her müşteriyle iletişim kurmak zaman ve operasyon maliyeti oluşturur. Ayrıca ilgisiz müşterilerin sık aranması müşteri deneyimini olumsuz etkileyebilir. Bu projede model, müşterileri vadeli mevduata abone olma olasılıklarına göre sıralamak için kullanılır.

Modelin olası kullanım biçimi şöyledir:

1. Kampanya başlamadan önce mevcut müşteri bilgileri modele verilir.
2. Her müşteri için abonelik olasılığı üretilir.
3. Çağrı merkezi, en yüksek olasılığa sahip müşterileri önceliklendirir.
4. Kampanya kapasitesi ve maliyetleri dikkate alınarak aranacak müşteri dilimi belirlenir.

Çalışma; yeniden üretilebilir pipeline yapısı, sızıntısız model değerlendirmesi ve açıklanabilir sonuçlarıyla üretim öncesi bir analitik prototip sunar. Gerçek ortamda kullanılmadan önce güncel kurum verisiyle yeniden doğrulanması gerekir.

## Veri seti

Projede UCI Machine Learning Repository'deki **Bank Marketing** veri seti kullanılmıştır. Veri, Portekiz'deki bir bankanın telefonla pazarlama kampanyalarına aittir.

- Gözlem sayısı: 45.211
- Girdi özelliği: 16
- Hedef değişken: `y`
- Problem türü: ikili sınıflandırma
- Pozitif sınıf: vadeli mevduata abone olan müşteri (`yes`)
- Pozitif sınıf oranı: %11,70
- Kaynak: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- DOI: [10.24432/C5K306](https://doi.org/10.24432/C5K306)
- Lisans: CC BY 4.0

Atıf: Moro, S., Rita, P. ve Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository.

Verinin projede kullanılan yerel kopyası `data/bank_marketing.csv` dosyasındadır. Veri yeniden indirilmek istenirse `src/download_data.py` çalıştırılabilir.

## Veri sızıntısı kararı

Veri setindeki `duration`, son telefon görüşmesinin süresidir. Görüşme süresi müşteri aranmadan önce bilinemez. İş problemi “hangi müşteriler aranmalı?” olarak tanımlandığı için bu değişkeni kullanmak geleceğe ait bilgiyi modele vermek ve gerçekçi olmayan performans elde etmek anlamına gelir.

Bu nedenle `duration`:

- keşifsel analizde incelenmiş,
- ana model pipeline'ından çıkarılmış,
- hiçbir modelin eğitiminde veya değerlendirmesinde kullanılmamıştır.

## Proje yapısı

```text
.
├── data/
│   ├── bank_marketing.csv
│   └── README.md
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_preprocessing_and_feature_engineering.ipynb
│   ├── 03_model_training_and_validation.ipynb
│   ├── 04_hyperparameter_tuning.ipynb
│   └── 05_final_model_and_test_evaluation.ipynb
├── outputs/                  Üretilmiş tablo, rapor ve grafikler
├── screenshots/              Proje sonuçlarının ekran görüntüleri
├── src/
│   ├── download_data.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── tuning.py
│   ├── phase1_eda.py
│   ├── phase2_preprocessing.py
│   ├── phase3_model_comparison.py
│   ├── phase4_hyperparameter_tuning.py
│   └── phase5_final_evaluation.py
├── tests/
│   └── test_preprocessing.py
├── requirements.txt
└── README.md
```

Notebook'lar numara sırasıyla okunabilir. Python modülleri aynı analizlerin tekrar çalıştırılabilir sürümüdür. Eğitilmiş model `models/final_random_forest_pipeline.joblib` olarak yerelde üretilir; binary dosya yeniden oluşturulabildiği için Git'e eklenmez.

## Kurulum

Proje Python 3.13.2 ile geliştirilmiş ve doğrulanmıştır. Python 3.11 veya daha yeni bir sürüm önerilir.

### Windows PowerShell

```powershell
git clone https://github.com/csezeze/bank-marketing-ml-final-project.git
cd bank-marketing-ml-final-project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS veya Linux

```bash
git clone https://github.com/csezeze/bank-marketing-ml-final-project.git
cd bank-marketing-ml-final-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Notebook'ları açmak için:

```powershell
jupyter lab
```

## Çalıştırma sırası

Veri dosyası repository içinde bulunduğundan ilk komut isteğe bağlıdır. İnternet bağlantısı olmadan Faz 1'den itibaren çalışılabilir.

```powershell
# İsteğe bağlı: veriyi UCI kaynağından yeniden indirir
python src/download_data.py

# Keşifsel veri analizi
python src/phase1_eda.py

# Ön işleme ve öznitelik mühendisliği
python -m src.phase2_preprocessing

# Model eğitimi ve validation karşılaştırması
python -m src.phase3_model_comparison

# Random Forest hiperparametre ayarlama
python -m src.phase4_hyperparameter_tuning

# Kilitli nihai model ve test değerlendirmesi
python -m src.phase5_final_evaluation
```

Hiperparametre araması 45 tam pipeline fit işlemi gerçekleştirir ve diğer aşamalardan daha uzun sürebilir.

Testleri çalıştırmak için:

```powershell
python -m unittest discover -s tests -v
```

## Keşifsel veri analizi

İlk incelemede:

- veri setinde tam satır bazında tekrar bulunmadığı,
- hedef sınıfın dengesiz olduğu,
- `job`, `education`, `contact` ve `poutcome` alanlarında eksik değer bulunduğu,
- `balance`, `campaign`, `pdays` ve `previous` alanlarında uç veya sıfır-ağırlıklı dağılımlar olduğu görülmüştür.

UCI istemcisi kaynak verideki `unknown` değerlerini `NaN` biçiminde okur. Bu değerler kategorik alanlarda ayrı bir `unknown` kategorisi olarak korunmuştur. `pdays=-1`, eksiklik değil, müşteriye önceki kampanyada ulaşılmadığını belirten anlamlı bir özel değerdir.

Aykırı değerler otomatik olarak silinmemiştir. Çok yüksek bakiye veya temas sayıları gerçek müşteri davranışlarını temsil edebileceği için bilgi kaybı yerine `RobustScaler` tercih edilmiştir.

## Ön işleme ve öznitelik mühendisliği

Veri, hedef oranı korunarak ve `random_state=42` kullanılarak ayrılmıştır:

| Küme | Satır | Oran | Pozitif sınıf oranı |
|---|---:|---:|---:|
| Train | 27.126 | %60 | %11,70 |
| Validation | 9.042 | %20 | %11,70 |
| Test | 9.043 | %20 | %11,70 |

Pipeline içinde uygulanan işlemler:

- sayısal eksik değerler için train medyanı,
- kategorik eksik değerler için `unknown` kategorisi,
- kategorik alanlar için `OneHotEncoder(handle_unknown="ignore")`,
- sayısal alanlar için `RobustScaler`,
- tüm öğrenilen dönüşümlerin yalnızca train verisinde fit edilmesi.

Üretilen iş anlamlı öznitelikler:

- `was_previously_contacted`: müşteriyle önceki kampanyada iletişim kurulup kurulmadığı,
- `total_contacts`: mevcut ve geçmiş kampanya temaslarının toplamı,
- `has_any_loan`: müşterinin konut veya ihtiyaç kredisine sahip olup olmadığı.

Değerleri 1–31 arasında olduğu için kaynakta `day_of_week` adıyla gelen alan `contact_day_of_month` olarak yeniden adlandırılmıştır.

## Öznitelik seçimi

One-hot encoding sonrasında 53 model özelliği oluşmuştur. Denetimli seçim, L1 düzenlileştirmeli Logistic Regression kullanan `SelectFromModel` ile model pipeline'ının içinde uygulanmıştır. Böylece öznitelik seçimi de her çapraz doğrulama fold'unda yalnızca eğitim kısmından öğrenilmiştir.

Seçici 53 özellikten 27'sini tutmuştur. Bu yaklaşım model karmaşıklığını azaltırken validation ve test verisinden bilgi sızmasını engeller.

## Model eğitimi ve karşılaştırma

Üç farklı sınıflandırma algoritması eğitilmiştir:

1. Logistic Regression
2. Decision Tree
3. Random Forest

Train kümesinde 5 katlı `StratifiedKFold` kullanılmıştır. Sınıf dengesizliği nedeniyle modellerde `class_weight="balanced"` uygulanmış; accuracy yanında precision, recall, F1, ROC-AUC ve özellikle PR-AUC değerlendirilmiştir.

Validation sonuçları:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0,7871 | 0,3009 | 0,6191 | 0,4049 | **0,7715** | **0,4072** |
| Logistic Regression | 0,7541 | 0,2652 | **0,6219** | 0,3719 | 0,7638 | 0,4043 |
| Decision Tree | **0,8154** | **0,3321** | 0,5709 | **0,4199** | 0,7607 | 0,3654 |

Birincil model seçim metriği validation PR-AUC olarak önceden belirlenmiştir. Pozitif sınıf azınlıkta olduğu ve müşteriler olasılık skoruna göre sıralanacağı için PR-AUC, accuracy'den daha açıklayıcıdır. Bu kurala göre Random Forest seçilmiştir.

## Hiperparametre ayarlama

Random Forest için 15 parametre adayı, train kümesinde 3 katlı `RandomizedSearchCV` ile değerlendirilmiştir. Optimizasyon metriği PR-AUC'dir.

Seçilen parametreler:

```text
n_estimators=250
max_depth=16
min_samples_split=10
min_samples_leaf=8
max_features="log2"
class_weight="balanced_subsample"
```

| Model | Validation F1 | Validation ROC-AUC | Validation PR-AUC |
|---|---:|---:|---:|
| Baseline Random Forest | 0,4049 | 0,7715 | 0,4072 |
| Tuned Random Forest | **0,4107** | **0,7804** | **0,4164** |

Bu sonuç yalnızca denenen arama uzayındaki en iyi adayı ifade eder; küresel optimum iddiası taşımaz. Test kümesi model veya hiperparametre seçimi sırasında kullanılmamıştır.

## Nihai test sonucu

Kilitlenen tuned Random Forest pipeline'ı, 36.168 satırlık train+validation birleşiminde yeniden eğitilmiş ve 9.043 satırlık bağımsız test kümesinde değerlendirilmiştir. Karar eşiği validation sonrasında değiştirilmemiş ve 0,50 olarak korunmuştur.

| Metrik | Test sonucu |
|---|---:|
| Accuracy | 0,7937 |
| Precision | 0,3080 |
| Recall | 0,6125 |
| F1 | 0,4099 |
| ROC-AUC | 0,7875 |
| PR-AUC | 0,4629 |

Confusion matrix:

|  | Tahmin: abone değil | Tahmin: abone |
|---|---:|---:|
| Gerçek: abone değil | 6.529 | 1.456 |
| Gerçek: abone | 410 | 648 |

Model pozitif müşterilerin %61,25'ini yakalamıştır. Precision değerinin %30,80 olması, daha fazla potansiyel aboneyi yakalamak karşılığında bazı gereksiz aramaların yapılacağını gösterir.

## Proje çıktıları

### Nihai test metrikleri

![Nihai test metrikleri](screenshots/02_final_test_metrics.png)

### Confusion matrix

![Nihai model confusion matrix](screenshots/03_confusion_matrix.png)

### ROC ve Precision–Recall eğrileri

![ROC ve Precision–Recall eğrileri](screenshots/04_roc_pr_curves.png)

### Kampanya hedefleme ve model açıklanabilirliği

![Kampanya hedefleme sonucu](screenshots/05_campaign_targeting.png)

![Random Forest öznitelik önemleri](screenshots/06_feature_importance.png)

Notebook'un tamamını gösteren uzun ekran görüntüsü `screenshots/01_full_project_report.png` dosyasında bulunur.

## Bankacılık açısından sonuç

Çağrı merkezi kapasitesinin müşterilerin %10'u ile sınırlı olduğu bir senaryoda müşteriler model olasılığına göre sıralanmıştır:

- Önceliklendirilen müşteri: 905
- Yakalanan gerçek abone: 462
- Precision@10%: %51,05
- Recall@10%: %43,67
- Lift@10%: **4,36 kat**

Rastgele seçilen %10'luk bir müşteri grubu yerine modelin önerdiği grup aranırsa abone yoğunluğu yaklaşık 4,36 kat artmaktadır. Bu sonuç modelin doğrudan “kredi ver/verme” gibi yüksek riskli bir karar yerine kampanya önceliklendirme aracı olarak kullanılmasını destekler.

## Model açıklanabilirliği

Random Forest'ın impurity tabanlı feature importance değerlerine göre en önemli değişkenler şunlardır:

1. `poutcome_success` — önceki kampanyanın başarılı olması
2. `contact_unknown` — iletişim kanalının bilinmemesi
3. `has_any_loan` — müşterinin herhangi bir krediye sahip olması
4. `campaign` — mevcut kampanyadaki temas sayısı
5. `contact_cellular` — mobil telefon iletişim kanalı

Bu değerler modelin tahmin sırasında hangi alanlardan daha fazla yararlandığını gösterir; nedensellik göstermez. Impurity tabanlı importance, sürekli veya çok seçenekli değişkenleri kayırabilir. Bu nedenle sonuçlar iş bilgisiyle birlikte yorumlanmalıdır.

## Sınırlılıklar ve etik değerlendirme

- Veri 2008–2010 dönemindeki tek bir ülke ve banka kampanyasına aittir.
- Müşteri davranışı, ürün koşulları ve iletişim kanalları zaman içinde değişebilir.
- Sınıf dağılımı dengesizdir; accuracy tek başına başarı göstergesi değildir.
- 0,50 karar eşiği gerçek arama maliyeti ve ürün getirisiyle optimize edilmemiştir.
- Üretilen olasılıklar ayrıca kalibre edilmemiştir.
- Demografik değişkenler müşteri gruplarında farklı etkilere neden olabilir; gerçek kullanım öncesinde adillik analizi gerekir.
- Model sonucu müşteriyi dışlamak için tek başına kullanılmamalı, kampanya planlamasına yardımcı bir skor olarak değerlendirilmelidir.
- Gerçek ortamda veri ve performans kayması izlenmeli, model düzenli olarak güncellenmelidir.

## Tekrar üretilebilirlik

- Rastgelelik kullanılan adımlarda `random_state=42` sabittir.
- Ön işleme, öznitelik seçimi ve model tek sklearn pipeline'ı içinde tutulur.
- Test kümesi model seçimi tamamlanana kadar kapalı tutulmuştur.
- Paket sürümleri `requirements.txt` içinde sabitlenmiştir.
- Veri kaynağı ve lisansı `data/README.md` içinde belgelenmiştir.
- Yedi otomatik test veri ayrımı, pipeline, öznitelik üretimi, tuning yapılandırması ve kampanya metriklerini kontrol eder.

## Temel çıktı dosyaları

- `outputs/phase3_validation_results.csv`: üç modelin validation sonuçları
- `outputs/phase3_validation_comparison.png`: model karşılaştırma grafiği
- `outputs/phase4_best_params.json`: seçilen hiperparametreler
- `outputs/phase4_validation_results.csv`: baseline/tuned karşılaştırması
- `outputs/phase5_test_metrics.csv`: nihai test metrikleri
- `outputs/phase5_confusion_matrix.png`: confusion matrix
- `outputs/phase5_roc_pr_curves.png`: ROC ve Precision–Recall eğrileri
- `outputs/phase5_feature_importance.csv`: öznitelik önem değerleri
- `outputs/phase5_feature_importance.png`: önem grafiği
- `outputs/phase5_business_metrics.csv`: top-%10 kampanya metrikleri

## Sonuç

Proje, banka kampanyalarında tüm müşterileri aynı öncelikle aramak yerine tahmin olasılığı yüksek müşterilere odaklanmanın mümkün olduğunu göstermektedir. Nihai modelin test PR-AUC değeri 0,4629'dur. En yüksek skorlu %10 müşteri hedeflendiğinde gerçek abonelerin %43,67'si yakalanmış ve rastgele hedeflemeye göre 4,36 kat lift elde edilmiştir.

Model gerçek üretim kullanımına hazır bir karar sistemi değildir; ancak veri sızıntısını önleyen, tekrar üretilebilir ve açıklanabilir bir makine öğrenmesi prototipi olarak bankacılık kampanya hedefleme ihtiyacına cevap vermektedir.
