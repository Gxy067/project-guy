# project-guy

โปรเจกต์สำหรับจัดเก็บและจัดการข้อมูลภาพสัตว์ (Animal Dataset) โดยดึงข้อมูลผ่าน Kaggle API (`kagglehub`)

## การติดตั้งและใช้งาน (Setup & Usage)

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
รันสคริปต์เพื่อดาวน์โหลดข้อมูลสัตว์ 15 หมวดหมู่ (1,944 รูป) เข้าสู่โฟลเดอร์ `data/raw/`:
```bash
python download_data.py
```

> **หมายเหตุ:** โฟลเดอร์ `data/` และไฟล์ภาพทั้งหมดถูกตั้งค่าใน `.gitignore` เพื่อป้องกันไม่ให้ถูกอัปโหลดขึ้น Git Repository
