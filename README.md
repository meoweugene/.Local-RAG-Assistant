# 🧠 Local RAG Assistant

Bu proje, tamamen yerel (local) çalışan, gizlilik odaklı, sıfır dış bağımlılığa (bulut servisleri veya ağır harici veritabanları olmadan) sahip gelişmiş bir **RAG (Retrieval-Augmented Generation)** asistanıdır. Bilgisayarınızın CPU'sunda çalışan ONNX formatındaki yapay zeka modelleriyle PDF, Word ve metin belgelerinizi anlamlandırarak sorularınızı yanıtlar.

Portfolyonuza veya bitirme projenize ekleyebileceğiniz, gerçek bir mühendislik ürünü kalitesinde tasarlanmıştır.

---

## 🚀 Öne Çıkan Özellikler & Mühendislik Yaklaşımı

### 1. Sıfır Harici Bağımlılıklı Vektör Veritabanı
* Harici bir Docker konteyneri veya internet bağlantısı gerektiren ağır vektör veritabanları (Chroma, Pinecone vb.) yerine **SQLite** tabanlı yerel bir depolama sistemi kurulmuştur.
* Vektör embeddings (1024 boyutlu `float32` dizileri) veritabanında `BLOB` olarak saklanır.
* Kosinüs benzerliği, normalize edilmiş vektörlerin matris çarpımı (dot product) kullanılarak **Numpy** ile yüksek performanslı şekilde hesaplanır.

### 2. Hibrit Arama (Hybrid Search) & Reranking (RRF)
* Sadece anlamsal (semantic) arama yapmak bazen anahtar kelimeleri gözden kaçırabilir. Bu projede:
  * **Sparse (Anahtar Kelime) Arama**: SQLite'ın yerel **FTS5** (Full Text Search) modülü kullanılarak native **BM25** skorlaması ile yapılır.
  * **Dense (Semantik) Arama**: `qwen3-embedding-0.6b` modeli ile üretilen vektör benzerliği üzerinden yürütülür.
* İki arama motorundan gelen sonuçlar, endüstri standardı olan **Reciprocal Rank Fusion (RRF)** algoritması kullanılarak birleştirilir ve yeniden sıralanır (Reranking).

### 3. Esnek & Performanslı Modeller (ONNX Runtime)
* **Embedding**: `qwen3-embedding-0.6b` modeli ONNX Runtime üzerinde çalışır. Model çıktılarına **Mean Pooling** ve **L2 Normalization** uygulanarak yüksek kaliteli vektörler elde edilir.
* **LLM Arayüzü**: `onnxruntime-genai` kütüphanesiyle iki farklı yerel model seçeneği sunulur:
  * **Qwen-0.6B**: Hızlı yanıtlar veren, CPU dostu, ultra hafif chat modeli.
  * **Phi-4-Reasoning (10.9GB)**: Karmaşık akıl yürütme adımları gerektiren sorular için derin düşünme yeteneğine sahip büyük model.
* **Bellek Dostu Çalışma (Lazy Loading)**: Seçilen LLM modeli dinamik olarak belleğe yüklenir ve model değiştirildiğinde eski model bellekten silinerek RAM tüketimi minimumda tutulur.

### 4. Metin Bölme (Chunking & Overlap)
* Dokümanlar kelime tabanlı kayan pencere (sliding window) yöntemiyle anlamlı parçalara (örneğin 400 kelime) bölünür.
* Parçalar arasında bilgi kaybı olmaması için belirlenen oranda (örneğin 40 kelime) üst üste binme (overlap) uygulanır.

---

## 🛠️ Proje Yapısı

```text
.Local-RAG-Assistant/
│
├── app.py                # Streamlit web arayüzü ve akış mantığı
├── database.py           # SQLite veritabanı, FTS5 FTS ve RRF Hibrit Arama
├── ingestion.py          # PDF, Word (.docx) ve TXT yükleme ve metin bölme
├── models.py             # ONNX Embedding ve LLM modellerinin yönetimi
├── requirements.txt      # Gerekli kütüphaneler listesi
├── README.md             # Proje dokümantasyonu
│
└── cache/
    └── models/
        └── Microsoft/    # ONNX formatındaki yerel yapay zeka modelleri
```

---

## ⚙️ Kurulum ve Çalıştırma

### 1. Gerekli Kütüphaneleri Yükleyin
Proje dizininde terminali açarak gerekli bağımlılıkları kurun:
```bash
pip install -r requirements.txt
```

### 2. Streamlit Arayüzünü Başlatın
Uygulamayı yerel tarayıcınızda çalıştırmak için aşağıdaki komutu yürütün:
```bash
streamlit run app.py
```
Uygulama otomatik olarak tarayıcınızda `http://localhost:8501` adresinde açılacaktır.

---

## 💡 Kullanım Kılavuzu

1. **Model Seçimi**: Sol menüden (Sidebar) donanımınıza uygun modeli seçin (varsayılan olarak hızlı test için Qwen-0.6B önerilir).
2. **Parametreleri Ayarlayın**: Metin bölme boyutu (Chunk Size), overlap oranı, retrieved chunk adedi ($K$) ve Hibrit Arama ağırlığı ($\alpha$) ayarlarını özelleştirin.
3. **Doküman Yükleyin**: Belgelerinizi (PDF, Word veya TXT) sürükleyip bırakarak sisteme yükleyin. Yüklenen dosyalar anında bölümlere ayrılacak, vektörleştirilecek ve yerel SQLite veri tabanınıza kaydedilecektir.
4. **Soru Sorun**: Alttaki sohbet kutusuna dokümanlarınızla ilgili bir soru yazın.
5. **Kaynakları İnceleyin**: LLM'in verdiği yanıtın hemen altında açılabilen **"Retrieved Document Chunks"** panelini inceleyerek hangi bilginin hangi dokümandan, hangi indeks numarasıyla ve hangi arama türüyle (Keyword, Vector veya Hybrid) getirildiğini görebilirsiniz.
