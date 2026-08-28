# project-guy

โปรเจกต์ Computer Vision Pipeline สำหรับจัดเก็บ วิเคราะห์ และเตรียมข้อมูลภาพสัตว์ (15 Classes, 1,944 รูป) พร้อมสำหรับการนำไปเทรนโมเดล Deep Learning

---

## โครงสร้างโปรเจกต์ (Project Structure)

```
Projectnew/
├── data/                       # โฟลเดอร์เก็บข้อมูลภาพ (ถูก ignore ใน Git)
│   ├── raw/                    # ข้อมูลดิบจาก Kaggle (15 classes)
│   ├── processed/              # ข้อมูลภาพหลังผ่านการทำ Standardize (224x224 RGB)
│   └── splits/                 # ข้อมูลที่แบ่งตาม Partition (train, val, test)
├── reports/                    # รายงานเชิงวิเคราะห์และรูปภาพประกอบ (Markdown Reports)
│   ├── eda/                    # รายงาน Exploratory Data Analysis
│   ├── preprocessing/          # รายงาน Image Preprocessing & Augmentation
│   └── data_splitting/         # รายงาน Stratified Data Splitting
├── src/                        # ซอร์สโค้ดหลักของโปรเจกต์
│   ├── __init__.py
│   ├── download_data.py        # ดึงข้อมูลจาก Kaggle API (kagglehub)
│   ├── eda.py                  # วิเคราะห์ข้อมูลเชิงลึก (EDA)
│   ├── preprocess.py           # Preprocessing & Data Augmentation Pipeline
│   └── split_data.py           # Stratified Splitting (70/15/15)
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

---

## ขั้นตอนการติดตั้งและรัน Pipeline (End-to-End Pipeline)

### 1. ติดตั้ง Dependencies
```bash
pip install -r requirements.txt
```

### 2. ตั้งค่า Kaggle API Credentials
คัดลอกไฟล์ `.env.example` ไปเป็น `.env` และกรอก Token/Key:
```bash
cp .env.example .env
```

### 3. ดาวน์โหลดชุดข้อมูล (Data Collection)
ดาวน์โหลดชุดข้อมูลสัตว์ 15 หมวดหมู่จาก Kaggle เข้าสู่ `data/raw/`:
```bash
python src/download_data.py
```

### 4. สำรวจและวิเคราะห์ข้อมูลเชิงลึก (Exploratory Data Analysis)
วิเคราะห์มิติภาพ ความสมดุลของคลาส และสร้างรายงาน EDA:
```bash
python src/eda.py
```
> ดูรายงานได้ที่: `reports/eda/eda_report.md`

### 5. เตรียมและประมวลผลรูปภาพ (Image Preprocessing & Augmentation)
ปรับขนาดภาพเป็น $224 \times 224$ RGB, ทำ Normalization, และสร้างฟังก์ชัน Data Augmentation:
```bash
python src/preprocess.py
```
> ดูรายงานได้ที่: `reports/preprocessing/preprocessing_report.md`

### 6. แบ่งชุดข้อมูล (Stratified Data Splitting)
แบ่งข้อมูล 70% Train / 15% Validation / 15% Test แบบ Stratified Random Sampling:
```bash
python src/split_data.py
```
> ดูรายงานได้ที่: `reports/data_splitting/data_splitting_report.md`
