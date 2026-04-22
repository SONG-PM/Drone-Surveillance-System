

## 📁 Klasör Yapısı

```
military_surveillance/
├── config/
│   ├── data.yaml            # Sınıflar ve veri yolları
│   └── train_config.yaml    # Eğitim hiperparametreleri
├── src/
│   ├── train.py             # Eğitim betiği
│   ├── validate.py          # Doğrulama / mAP hesaplama
│   ├── predict.py           # Çıkarım (görsel / video / stream)
│   └── utils/
│       ├── data_utils.py    # Veri hazırlığı yardımcıları
│       └── metrics.py       # Ek metrikler / logging
├── scripts/
│   ├── prepare_dataset.py   # Roboflow / Kaggle veri seti hazırlayıcı
│   └── download_weights.py  # Pre-trained ağırlık indirici
├── data/                    # (gitignored) ham ve işlenmiş veri
├── weights/                 # (gitignored) model ağırlıkları
├── runs/                    # (gitignored) eğitim çıktıları
└── notebooks/               # Keşifsel analiz
```


### 1. Ortam kurulumu

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **GPU için:** PyTorch'u CUDA versiyonunuza göre [pytorch.org](https://pytorch.org/get-started/locally/) üzerinden yeniden kurun.

### 2. Pre-trained ağırlık indir

```bash
python scripts/download_weights.py --model yolo11n
```

### 3. Veri setini yerleştir

Veri seti YOLO formatında aşağıdaki yapıda olmalı:
```
data/processed/
├── images/{train,val,test}/*.jpg
└── labels/{train,val,test}/*.txt
```

`scripts/prepare_dataset.py` Roboflow çıktısını bu yapıya dönüştürür.

### 4. Smoke test (gerçek eğitim öncesi)

```bash
python src/train.py --config config/train_config.yaml --epochs 2 --batch 4
```

2 epoch'ta bir çıktı klasörü oluştuysa pipeline sağlamdır.

### 5. Tam eğitim

```bash
python src/train.py --config config/train_config.yaml
```

### 6. Değerlendirme

```bash
python src/validate.py --weights runs/train/exp/weights/best.pt
```

### 7. Çıkarım

```bash
# Tek görsel
python src/predict.py --weights runs/train/exp/weights/best.pt --source path/to/image.jpg

# Video
python src/predict.py --weights runs/train/exp/weights/best.pt --source path/to/video.mp4

# RTSP stream (drone / simülatör)
python src/predict.py --weights runs/train/exp/weights/best.pt --source rtsp://...
```

## 🔁 Branch Stratejisi

- `main` — stabil, çalışan sürüm
- `dev` — entegrasyon dalı
- `feat/<isim>` — bireysel çalışma dalları (örn. `feat/data-pipeline`)

PR'lar `dev`'e açılır, haftalık demo öncesi `main`'e merge edilir.

## 📝 Notlar

- Tüm deneyleri `runs/` altında versiyonlayın, manuel olarak silmeyin — karşılaştırma için lazım olur.
- `config/train_config.yaml`'daki her değişikliği commit mesajında gerekçelendirin ("lr 0.01→0.005, val loss plato yaptığı için").
- Hiperparametre aramalarını `runs/sweep/` altında toplayın.
