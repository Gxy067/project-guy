# รายงานสรุปผลโครงการภาพรวม (Project Summary Report)
## Animal Image Classification: End-to-End Computer Vision Data Pipeline

**เจ้าของโปรเจกต์:** Gxy067  
**ชื่อชุดข้อมูล:** Animal Dataset (`likhon148/animal-data`)  
**จำนวนข้อมูลทั้งหมด:** 1,944 รูปภาพ ใน 15 หมวดหมู่สัตว์  

---

## 1. บทสรุปผู้บริหาร (Executive Summary)

โครงการนี้จัดทำขึ้นเพื่อพัฒนา **Automated Computer Vision Data Pipeline** ตั้งแต่ขั้นตอนการดึงข้อมูลจาก Kaggle API, การสำรวจและวิเคราะห์คุณลักษณะข้อมูลเชิงลึก (EDA), การทำความสะอาดและปรับสภาพรูปภาพ (Image Preprocessing & Augmentation) จนถึงการแบ่งชุดข้อมูลตามหลักสถิติ (Stratified Train/Val/Test Splitting) ที่ปราศจากปัญหา Data Leakage 100% พร้อมสำหรับการนำไป Train โมเดล Deep Learning (เช่น ResNet, MobileNet, EfficientNet, Vision Transformer) ทันที

```mermaid
graph LR
    Kaggle["Kaggle API<br/>(kagglehub)"] --> Download["1. Data Collection<br/>(src/download_data.py)"]
    Download --> Raw["data/raw/<br/>(1,944 Images)"]
    Raw --> EDA["2. Exploratory Data Analysis<br/>(src/eda.py)"]
    EDA --> ReportEDA["reports/eda/<br/>(eda_report.md)"]
    Raw --> Preprocess["3. Image Preprocessing<br/>(src/preprocess.py)"]
    Preprocess --> Processed["data/processed/<br/>(224x224 RGB)"]
    Processed --> Splitting["4. Stratified Data Splitting<br/>(src/split_data.py)"]
    Splitting --> Splits["data/splits/<br/>Train (70%) / Val (15%) / Test (15%)"]
```

---

## 2. ผลการดำเนินงานในแต่ละขั้นตอน (Pipeline Stages & Findings)

### ขั้นตอนที่ 1: การรวบรวมข้อมูล (Data Collection)
- **แหล่งข้อมูล:** `likhon148/animal-data` บน Kaggle Hub
- **การจัดการความปลอดภัย (Security):** ใช้ระบบ `.env` ในการเก็บ Kaggle API Key พร้อมทั้งตั้งค่า `.gitignore` เพื่อป้องกันไม่ให้ข้อมูลภาพขนาดใหญ่และ API Key รั่วไหลขึ้น Git Repository
- **สคริปต์หลัก:** [src/download_data.py](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/src/download_data.py)

---

### ขั้นตอนที่ 2: การสำรวจและวิเคราะห์ข้อมูลเชิงลึก (Exploratory Data Analysis - EDA)
- **สคริปต์หลัก:** [src/eda.py](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/src/eda.py)
- **รายงานฉบับเต็ม:** [reports/eda/eda_report.md](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/reports/eda/eda_report.md)

#### ตารางสรุปสถิติสำคัญ:
| คุณลักษณะ (Attribute) | ค่าทางสถิติที่ตรวจพบ | ข้อสรุปเชิงการประยุกต์ใช้ |
| :--- | :--- | :--- |
| **จำนวนรูปภาพทั้งหมด** | **1,944 รูป** | สัตว์ 15 หมวดหมู่ |
| **ความสมดุลของคลาส (Imbalance Ratio)** | **1.12 : 1** (122 - 137 รูป/คลาส) | ข้อมูลมีความสมดุลสูงมาก ไม่จำเป็นต้อง Over/Under-sampling |
| **ความสมบูรณ์ของไฟล์ (Integrity)** | **100% Valid (0 Corrupted)** | ไฟล์ทุกรูปสามารถเปิดและ Decode ได้สมบูรณ์ |
| **มิติขนาดภาพเดิม** | **$224 \times 224$ pixels** | อัตราส่วน Aspect Ratio 1.0 (สี่เหลี่ยมจัตุรัส) |
| **ระบบสี (Color Space)** | **RGB (3 Channels)** 100% | มีค่าเฉลี่ยความสว่างช่องสี R: 105.6, G: 103.8, B: 87.0 |

---

### ขั้นตอนที่ 3: การเตรียมและปรับสภาพรูปภาพ (Image Preprocessing & Augmentation)
- **สคริปต์หลัก:** [src/preprocess.py](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/src/preprocess.py)
- **รายงานฉบับเต็ม:** [reports/preprocessing/preprocessing_report.md](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/reports/preprocessing/preprocessing_report.md)

#### ข้อกำหนดมาตรฐานของรูปภาพ (Standardization Pipeline):
1. **Target Resolution:** $224 \times 224$ pixels ด้วยอัลกอริทึม **Lanczos Interpolation**
2. **Color Mode:** แปลงทุกภาพให้อยู่ในมาตรฐาน RGB 3-Channel เสมอ
3. **Pixel Scaling & Normalization:** ปรับสเกลให้อยู่ในช่วง $[0.0, 1.0]$ Float32 และคำนวณ Z-Score ตามค่าสถิติมาตรฐานของ ImageNet:
   $$\text{Normalized} = \frac{\text{Image} - \mu}{\sigma}, \quad \mu=[0.485, 0.456, 0.406], \sigma=[0.229, 0.224, 0.225]$$
4. **Data Augmentation:** สำหรับชุด Train Set เพื่อเพิ่มความทนทานของโมเดล:
   - Random Horizontal Flip ($p=0.5$)
   - Random Small Rotation ($\pm 15^\circ$)
   - Random Color Jitter (Brightness/Contrast/Saturation $\pm 15\%$)

---

### ขั้นตอนที่ 4: การแบ่งชุดข้อมูล (Stratified Data Splitting)
- **สคริปต์หลัก:** [src/split_data.py](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/src/split_data.py)
- **รายงานฉบับเต็ม:** [reports/data_splitting/data_splitting_report.md](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/reports/data_splitting/data_splitting_report.md)

#### สัดส่วนและการกระจายตัว:
| Partition | สัดส่วน (%) | จำนวนรูปภาพ (Images) | บทบาทหน้าที่ |
| :--- | :---: | :---: | :--- |
| **Train Set** | **70%** | **1,357 รูป** | ป้อนให้โมเดลเรียนรู้และปรับ Weight |
| **Validation Set** | **15%** | **291 รูป** | ปรับจูน Hyperparameters และ Early Stopping |
| **Test Set** | **15%** | **296 รูป** | ประเมินผลความแม่นยำขั้นสุดท้ายบน Unseen Data |
| **รวมทั้งหมด** | **100%** | **1,944 รูป** | รักษาสัดส่วนสัตว์ทั้ง 15 คลาสเท่ากันในทุก Partition |

- **การตรวจสอบ Data Leakage:** ยืนยัน $Train \cap Val = \emptyset$, $Train \cap Test = \emptyset$, $Val \cap Test = \emptyset$ (ความซ้ำซ้อนเป็น 0% ผ่านการทดสอบ 100%)

---

## 3. โครงสร้างไฟล์และรายงานทั้งหมดในระบบ

```
Projectnew/
├── data/
│   ├── raw/                    # Raw Kaggle images (15 classes)
│   ├── processed/              # Preprocessed 224x224 RGB images
│   └── splits/                 # Train / Val / Test partitioned folders
├── reports/
│   ├── PROJECT_SUMMARY_REPORT.md
│   ├── eda/
│   │   ├── eda_report.md
│   │   ├── dataset_catalog.csv
│   │   └── figures/            # Distribution & dimension graphs
│   ├── preprocessing/
│   │   ├── preprocessing_report.md
│   │   └── figures/            # Augmentation sample visualizations
│   └── data_splitting/
│       ├── data_splitting_report.md
│       ├── splits_manifest.csv # Manifest tracking every image
│       └── figures/            # Split ratio and class breakdown charts
├── src/
│   ├── __init__.py
│   ├── download_data.py
│   ├── eda.py
│   ├── preprocess.py
│   └── split_data.py
├── run_pipeline.bat            # Single-click pipeline runner
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 4. ตัวอย่างการนำไปเทรนโมเดล (Model Training Integration)

ชุดข้อมูลถูกจัดเก็บในโครงสร้าง `ImageFolder` มาตรฐาน ซึ่งสามารถนำไปโหลดเข้าสู่ PyTorch / TensorFlow ได้โดยตรง:

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. นิยาม Transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. สร้าง Datasets
train_dataset = datasets.ImageFolder("data/splits/train", transform=train_transform)
val_dataset = datasets.ImageFolder("data/splits/val", transform=val_test_transform)
test_dataset = datasets.ImageFolder("data/splits/test", transform=val_test_transform)

# 3. สร้าง DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

print(f"Loaded {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test samples across {len(train_dataset.classes)} classes.")
```

---

## 5. สรุปผลและการสั่งรันแบบอัตโนมัติ

ผู้ใช้งานสามารถรันกระบวนการทั้งหมดในขั้นตอนเดียวได้อย่างสะดวกผ่านไฟล์:
```cmd
run_pipeline.bat
```
หรือรันผ่านคำสั่ง Python ตามลำดับใน [README.md](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/README.md)
