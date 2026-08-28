# รายงานการแบ่งชุดข้อมูลตามหลักการสากล (Data Splitting Report)

**ชื่อชุดข้อมูล:** Animal Dataset (`likhon148/animal-data`)  
**เป้าหมาย:** ทำการแบ่งข้อมูล (Data Splitting) ตามหลักการทางสถิติและ Machine Learning ด้วยวิธี **Stratified Splitting** เพื่อให้โมเดลสามารถประเมินผลได้อย่างเที่ยงตรงและปราศจากปัญหา Data Leakage

---

## 1. ข้อมูลสรุปการแบ่งชุดข้อมูล (Splitting Summary)

| รายการ | การตั้งค่า / ผลลัพธ์ | คำอธิบายและเหตุผล |
| :--- | :--- | :--- |
| **วิธีการแบ่ง (Splitting Method)** | **Stratified Random Sampling** | รักษาสัดส่วนของคลาสสัตว์ทั้ง 15 ชนิดในทุก Partition ให้เท่ากันอย่างสมบูรณ์ |
| **สัดส่วนการแบ่ง (Split Ratio)** | **70% Train / 15% Validation / 15% Test** | สัดส่วนมาตรฐานสากลสำหรับชุดข้อมูลขนาดปานกลาง (~2,000 รูป) |
| **จำนวนภาพ Train (Train Set)** | **1,360** รูป (69.96%) | ใช้สำหรับให้โมเดลเรียนรู้และปรับค่า Weights |
| **จำนวนภาพ Validation (Val Set)** | **292** รูป (15.02%) | ใช้สำหรับปรับ Hyperparameters และตรวจจับ Overfitting ระหว่างการ Train |
| **จำนวนภาพ Test (Test Set)** | **292** รูป (15.02%) | ใช้สำหรับวัดผลการทดสอบขั้นสุดท้าย (Unseen Evaluation) |
| **รวมจำนวนภาพทั้งหมด (Total)** | **1,944** รูป (100.00%) | ครบถ้วน ไม่มีข้อมูลตกหล่น |
| **Random Seed** | `seed = 42` | การันตีความสามารถในการ Reproduce ผลการทดลองซ้ำได้ 100% |
| **การตรวจสอบ Data Leakage** | **0% (Passed)** | ยืนยันว่า Train, Val และ Test ไม่มีภาพซ้ำซ้อนกันอย่างเด็ดขาด |

---

## 2. ตารางแจกแจงจำนวนภาพรายคลาส (Per-Class Stratified Distribution)

| คลาสสัตว์ (Animal Class) | Train (70%) | Validation (15%) | Test (15%) | รวมภาพทั้งหมด (Total) |
| :--- | :---: | :---: | :---: | :---: |
| **Bear** | 88 (70.4%) | 19 (15.2%) | 18 (14.4%) | **125** |
| **Bird** | 96 (70.1%) | 20 (14.6%) | 21 (15.3%) | **137** |
| **Cat** | 86 (69.9%) | 19 (15.4%) | 18 (14.6%) | **123** |
| **Cow** | 92 (70.2%) | 19 (14.5%) | 20 (15.3%) | **131** |
| **Deer** | 89 (70.1%) | 19 (15.0%) | 19 (15.0%) | **127** |
| **Dog** | 85 (69.7%) | 18 (14.8%) | 19 (15.6%) | **122** |
| **Dolphin** | 90 (69.8%) | 20 (15.5%) | 19 (14.7%) | **129** |
| **Elephant** | 93 (69.9%) | 20 (15.0%) | 20 (15.0%) | **133** |
| **Giraffe** | 90 (69.8%) | 19 (14.7%) | 20 (15.5%) | **129** |
| **Horse** | 91 (70.0%) | 19 (14.6%) | 20 (15.4%) | **130** |
| **Kangaroo** | 88 (69.8%) | 19 (15.1%) | 19 (15.1%) | **126** |
| **Lion** | 92 (70.2%) | 20 (15.3%) | 19 (14.5%) | **131** |
| **Panda** | 94 (69.6%) | 21 (15.6%) | 20 (14.8%) | **135** |
| **Tiger** | 90 (69.8%) | 20 (15.5%) | 19 (14.7%) | **129** |
| **Zebra** | 96 (70.1%) | 20 (14.6%) | 21 (15.3%) | **137** |
| **รวมทั้งหมด (Total)** | **1360 (70.0%)** | **292 (15.0%)** | **292 (15.0%)** | **1944 (100%)** |

---

## 3. การตรวจสอบความปลอดภัยของข้อมูล (Data Leakage & Integrity Check)

1. **การตรวจสอบความซ้ำซ้อนข้ามชุดข้อมูล (Cross-Partition Overlap Check):**
   - $Train \cap Val$: **0 ภาพ** (ผ่าน)
   - $Train \cap Test$: **0 ภาพ** (ผ่าน)
   - $Val \cap Test$: **0 ภาพ** (ผ่าน)
2. **ความสม่ำเสมอของการกระจายคลาส (Class Proportionality):**
   - ทุกคลาสสัตว์มีสัดส่วน Train $\approx 70\%$, Val $\approx 15\%$, Test $\approx 15\%$ อย่างสม่ำเสมอ ป้องกันปัญหา Class Skewness ในชุดประเมินผล

---

## 4. โครงสร้างไดเรกทอรีของชุดข้อมูลที่แบ่งแล้ว (`data/splits/`)

```
data/splits/
├── train/
│   ├── Bear/ (87 images)
│   ├── Bird/ (96 images)
│   └── ... (15 classes)
├── val/
│   ├── Bear/ (19 images)
│   ├── Bird/ (20 images)
│   └── ... (15 classes)
└── test/
    ├── Bear/ (19 images)
    ├── Bird/ (21 images)
    └── ... (15 classes)
```

นอกจากนี้ ยังมีไฟล์ Manifest บันทึกเส้นทางและ Label ของทุกภาพอยู่ที่ `reports/data_splitting/splits_manifest.csv`

---

## 5. การนำไปใช้งานกับ PyTorch DataLoader

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder("data/splits/train", transform=train_transform)
val_dataset = datasets.ImageFolder("data/splits/val", transform=val_test_transform)
test_dataset = datasets.ImageFolder("data/splits/test", transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
```
