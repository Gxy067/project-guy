# 🐾 Animal Image Classification: Data Pipeline & Preprocessing

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-likhon148%2Fanimal--data-orange.svg)](https://www.kaggle.com/datasets/likhon148/animal-data)

ระบบ **Automated Computer Vision Data Pipeline** สำหรับชุดข้อมูลจำแนกประเภทสัตว์ 15 ชนิด (1,944 ภาพ) ตั้งแต่การดึงข้อมูลผ่าน Kaggle API, การสำรวจและวิเคราะห์ข้อมูลเชิงลึก (EDA), การทำ Image Preprocessing & Augmentation จนถึงการแบ่งชุดข้อมูลแบบ Stratified Splitting (70/15/15) พร้อมรายงานฉบับสมบูรณ์

---

## 🚀 การรัน Pipeline ในคำสั่งเดียว (Single-Click Automation)

ผู้ใช้งานบน Windows สามารถรันกระบวนการทั้งหมดตั้งแต่ต้นจนจบได้ในคลิกเดียวผ่านไฟล์ Batch Script:

```cmd
run_pipeline.bat
```

> **หมายเหตุ:** สคริปต์จะตรวจสอบ Python, ติดตั้ง Dependencies, ดึงข้อมูลจาก Kaggle, ทำ EDA, Preprocess รูปภาพ และแบ่ง Train/Val/Test ให้อัตโนมัติพร้อมสร้างรายงานทุกขั้นตอน

---

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```
Projectnew/
│
├── data/                               # โฟลเดอร์จัดเก็บข้อมูลภาพ (ถูก ignore ใน Git)
│   ├── raw/                            # ข้อมูลภาพดิบ 15 หมวดหมู่จาก Kaggle
│   ├── processed/                      # ข้อมูลภาพมาตรฐาน 224x224 RGB
│   └── splits/                         # ข้อมูลที่แบ่ง Train (70%), Val (15%), Test (15%)
│
├── reports/                            # รายงานการวิเคราะห์และรูปภาพกราฟสถิติ
│   ├── PROJECT_SUMMARY_REPORT.md       # รายงานสรุปผลภาพรวมทั้งโครงการ
│   ├── eda/                            # รายงานการสำรวจข้อมูลเชิงลึก (EDA)
│   │   ├── eda_report.md
│   │   ├── dataset_catalog.csv
│   │   └── figures/
│   ├── preprocessing/                  # รายงานการ Preprocess และ Augmentation
│   │   ├── preprocessing_report.md
│   │   └── figures/
│   └── data_splitting/                 # รายงานการแบ่งชุดข้อมูล (Stratified Split)
│       ├── data_splitting_report.md
│       ├── splits_manifest.csv
│       └── figures/
│
├── src/                                # ซอร์สโค้ดหลักของโปรเจกต์
│   ├── __init__.py
│   ├── download_data.py                # Step 1: ดึงข้อมูลจาก Kaggle API (kagglehub)
│   ├── eda.py                          # Step 2: สำรวจและวิเคราะห์สถิติภาพ (EDA)
│   ├── preprocess.py                   # Step 3: Preprocessing & Data Augmentation Pipeline
│   └── split_data.py                   # Step 4: แบ่งข้อมูลแบบ Stratified Sampling
│
├── run_pipeline.bat                    # Batch Script สำหรับรัน Pipeline ทั้งหมดในคลิกเดียว
├── .env.example                        # ไฟล์ตัวอย่างตั้งค่า Kaggle Credentials
├── .gitignore                          # ป้องกันไม่ให้อัปโหลดภาพและ API Key ขึ้น Git
├── README.md                           # คู่มือการใช้งานโปรเจกต์
└── requirements.txt                    # รายการไลบรารี Dependencies
```

---

## 🛠️ การติดตั้งและรันตามลำดับขั้นตอน (Manual Execution)

### 1. ติดตั้ง Dependencies
```bash
pip install -r requirements.txt
```

### 2. ตั้งค่า Kaggle API Key
คัดลอก `.env.example` ไปเป็น `.env` และกรอก Token:
```bash
cp .env.example .env
```

### 3. ดาวน์โหลดชุดข้อมูล (Data Collection)
```bash
python src/download_data.py
```
> ดาวน์โหลดภาพ 1,944 รูป จาก Kaggle Hub (`likhon148/animal-data`) ลงสู่ `data/raw/`

### 4. สำรวจและวิเคราะห์ข้อมูลเชิงลึก (Exploratory Data Analysis)
```bash
python src/eda.py
```
> สร้างรายงาน [reports/eda/eda_report.md](reports/eda/eda_report.md) และแคตตาล็อก [reports/eda/dataset_catalog.csv](reports/eda/dataset_catalog.csv)

### 5. เตรียมและประมวลผลรูปภาพ (Image Preprocessing & Augmentation)
```bash
python src/preprocess.py
```
> ปรับขนาดภาพเป็น $224 \times 224$ RGB, ทำ ImageNet Z-Score Normalization และสร้างฟังก์ชัน Augmentation ไว้ใน [src/preprocess.py](src/preprocess.py)  
> ดูรายงานได้ที่: [reports/preprocessing/preprocessing_report.md](reports/preprocessing/preprocessing_report.md)

### 6. แบ่งชุดข้อมูล (Stratified Data Splitting)
```bash
python src/split_data.py
```
> แบ่งข้อมูลแบบ Stratified Random Sampling (70% Train, 15% Val, 15% Test) ล็อค `seed=42` ปราศจาก Data Leakage  
> ดูรายงานได้ที่: [reports/data_splitting/data_splitting_report.md](reports/data_splitting/data_splitting_report.md)

---

## 📊 สรุปสถิติชุดข้อมูล (Dataset Summary)

- **จำนวนภาพทั้งหมด:** 1,944 รูปภาพ
- **จำนวนคลาส:** 15 หมวดหมู่ (Bear, Bird, Cat, Cow, Deer, Dog, Dolphin, Elephant, Giraffe, Horse, Kangaroo, Lion, Panda, Tiger, Zebra)
- **มิติภาพมาตรฐาน:** $224 \times 224$ pixels (RGB 3 Channels)
- **การแบ่งชุดข้อมูล:**
  - **Train:** 1,357 รูป (70.0%)
  - **Validation:** 291 รูป (15.0%)
  - **Test:** 296 รูป (15.0%)
- **Data Leakage:** 0% (Disjoint Sets)

---

## 🧠 การนำไปใช้งานกับโมเดล Deep Learning (PyTorch Example)

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder("data/splits/train", transform=train_transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
```

---

## 📄 รายงานทั้งหมดของโครงการ (Project Reports)

1. 📑 **[รายงานสรุปภาพรวมโครงการ (Master Project Summary)](reports/PROJECT_SUMMARY_REPORT.md)**
2. 🔍 **[รายงานการสำรวจและวิเคราะห์ข้อมูลเชิงลึก (EDA Report)](reports/eda/eda_report.md)**
3. ⚙️ **[รายงานการเตรียมและประมวลผลภาพ (Preprocessing Report)](reports/preprocessing/preprocessing_report.md)**
4. 📐 **[รายงานการแบ่งชุดข้อมูล (Data Splitting Report)](reports/data_splitting/data_splitting_report.md)**
