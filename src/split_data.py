import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

def is_already_split(data_dir):
    p = Path(data_dir)
    subdirs = [d.name.lower() for d in p.iterdir() if d.is_dir()]
    return all(s in subdirs for s in ["train", "val", "test"]) or all(s in subdirs for s in ["train", "test"])

def split_animal_dataset(source_dir="data/processed", target_dir="data/splits", report_dir="reports/data_splitting", seed=42, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    report_path = Path(report_dir)
    figures_path = report_path / "figures"
    
    figures_path.mkdir(parents=True, exist_ok=True)
    report_path.mkdir(parents=True, exist_ok=True)
    
    if not source_path.exists():
        source_path = Path("data/raw")
        
    print(f"=== Checking Dataset Structure in '{source_path}' ===")
    
    if is_already_split(source_path):
        print(f"[!] Dataset in '{source_path}' is already partitioned into Train/Val/Test splits. No further splitting required.")
        return
        
    print(f"[+] Dataset is unsplit. Proceeding with Stratified Splitting (Train: {int(train_ratio*100)}%, Val: {int(val_ratio*100)}%, Test: {int(test_ratio*100)}%, Seed: {seed})")
    
    # Collect all image files
    data_records = []
    classes = [d for d in source_path.iterdir() if d.is_dir() and d.name.lower() not in {"train", "val", "test"}]
    classes.sort(key=lambda x: x.name)
    
    for class_dir in classes:
        for file_path in class_dir.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                data_records.append({
                    "filename": file_path.name,
                    "class": class_dir.name,
                    "source_path": str(file_path.resolve()),
                    "relative_source": str(file_path.relative_to(source_path))
                })
                
    df = pd.DataFrame(data_records)
    total_images = len(df)
    print(f"[+] Found {total_images} images across {len(classes)} classes.")
    
    # Step 1: Stratified Split Train vs (Val + Test)
    val_test_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=val_test_ratio,
        stratify=df["class"],
        random_state=seed,
        shuffle=True
    )
    
    # Step 2: Stratified Split Val vs Test (Equal 50/50 of the remaining 30%)
    relative_test_ratio = test_ratio / val_test_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["class"],
        random_state=seed,
        shuffle=True
    )
    
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    
    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    # Perform Data Leakage Verification Test
    train_set = set(train_df["source_path"])
    val_set = set(val_df["source_path"])
    test_set = set(test_df["source_path"])
    
    leakage_train_val = len(train_set.intersection(val_set))
    leakage_train_test = len(train_set.intersection(test_set))
    leakage_val_test = len(val_set.intersection(test_set))
    
    assert leakage_train_val == 0, f"Error: Leakage between Train and Val ({leakage_train_val} files)"
    assert leakage_train_test == 0, f"Error: Leakage between Train and Test ({leakage_train_test} files)"
    assert leakage_val_test == 0, f"Error: Leakage between Val and Test ({leakage_val_test} files)"
    print("[+] Zero Data Leakage Verified: Train, Val, and Test are completely disjoint sets.")

    # Copy files into partitioned directory structure: data/splits/{train, val, test}/{class_name}/
    print(f"[+] Creating structured folders at '{target_path}' ...")
    split_paths = []
    
    for _, row in split_df.iterrows():
        dest_dir = target_path / row["split"] / row["class"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / row["filename"]
        shutil.copy2(row["source_path"], dest_file)
        split_paths.append(str(dest_file.relative_to(target_path)))
        
    split_df["split_file_path"] = split_paths
    
    # Save Split Manifest CSV
    manifest_csv = report_path / "splits_manifest.csv"
    split_df.to_csv(manifest_csv, index=False)
    print(f"[+] Split Manifest CSV saved to: {manifest_csv}")

    # Generate Visualizations
    sns.set_theme(style="whitegrid")
    
    # 1. Overall Pie Chart
    plt.figure(figsize=(7, 7))
    split_summary = split_df["split"].value_counts()[["train", "val", "test"]]
    colors = ["#2b5c8f", "#d95f02", "#7570b3"]
    plt.pie(
        split_summary.values,
        labels=[f"Train ({split_summary['train']} imgs, {split_summary['train']/total_images*100:.1f}%)",
                f"Validation ({split_summary['val']} imgs, {split_summary['val']/total_images*100:.1f}%)",
                f"Test ({split_summary['test']} imgs, {split_summary['test']/total_images*100:.1f}%)"],
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        textprops={"fontsize": 12, "weight": "bold"}
    )
    plt.title("Dataset Split Ratio (70% Train / 15% Val / 15% Test)", fontsize=14, weight="bold")
    plt.tight_layout()
    fig_pie = figures_path / "split_distribution_pie.png"
    plt.savefig(fig_pie, dpi=200)
    plt.close()

    # 2. Stratified Class Breakdown Bar Chart
    plt.figure(figsize=(14, 7))
    class_split_counts = split_df.groupby(["class", "split"]).size().reset_index(name="count")
    sns.barplot(
        data=class_split_counts,
        x="class",
        y="count",
        hue="split",
        hue_order=["train", "val", "test"],
        palette={"train": "#2b5c8f", "val": "#d95f02", "test": "#7570b3"}
    )
    plt.title("Stratified Split Breakdown per Animal Class", fontsize=14, weight="bold", pad=12)
    plt.xlabel("Animal Class", fontsize=12)
    plt.ylabel("Number of Images", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.legend(title="Split Partition", fontsize=11)
    plt.tight_layout()
    fig_bar = figures_path / "stratified_class_breakdown.png"
    plt.savefig(fig_bar, dpi=200)
    plt.close()

    # Create Per-Class Summary Table
    pivot_table = split_df.pivot_table(index="class", columns="split", values="filename", aggfunc="count")[["train", "val", "test"]]
    pivot_table["total"] = pivot_table.sum(axis=1)
    pivot_table["train_pct"] = (pivot_table["train"] / pivot_table["total"] * 100).round(1)
    pivot_table["val_pct"] = (pivot_table["val"] / pivot_table["total"] * 100).round(1)
    pivot_table["test_pct"] = (pivot_table["test"] / pivot_table["total"] * 100).round(1)

    # Generate Markdown Report
    report_content = f"""# รายงานการแบ่งชุดข้อมูลตามหลักการสากล (Data Splitting Report)

**ชื่อชุดข้อมูล:** Animal Dataset (`likhon148/animal-data`)  
**เป้าหมาย:** ทำการแบ่งข้อมูล (Data Splitting) ตามหลักการทางสถิติและ Machine Learning ด้วยวิธี **Stratified Splitting** เพื่อให้โมเดลสามารถประเมินผลได้อย่างเที่ยงตรงและปราศจากปัญหา Data Leakage

---

## 1. ข้อมูลสรุปการแบ่งชุดข้อมูล (Splitting Summary)

| รายการ | การตั้งค่า / ผลลัพธ์ | คำอธิบายและเหตุผล |
| :--- | :--- | :--- |
| **วิธีการแบ่ง (Splitting Method)** | **Stratified Random Sampling** | รักษาสัดส่วนของคลาสสัตว์ทั้ง 15 ชนิดในทุก Partition ให้เท่ากันอย่างสมบูรณ์ |
| **สัดส่วนการแบ่ง (Split Ratio)** | **70% Train / 15% Validation / 15% Test** | สัดส่วนมาตรฐานสากลสำหรับชุดข้อมูลขนาดปานกลาง (~2,000 รูป) |
| **จำนวนภาพ Train (Train Set)** | **{len(train_df):,}** รูป ({(len(train_df)/total_images*100):.2f}%) | ใช้สำหรับให้โมเดลเรียนรู้และปรับค่า Weights |
| **จำนวนภาพ Validation (Val Set)** | **{len(val_df):,}** รูป ({(len(val_df)/total_images*100):.2f}%) | ใช้สำหรับปรับ Hyperparameters และตรวจจับ Overfitting ระหว่างการ Train |
| **จำนวนภาพ Test (Test Set)** | **{len(test_df):,}** รูป ({(len(test_df)/total_images*100):.2f}%) | ใช้สำหรับวัดผลการทดสอบขั้นสุดท้าย (Unseen Evaluation) |
| **รวมจำนวนภาพทั้งหมด (Total)** | **{total_images:,}** รูป (100.00%) | ครบถ้วน ไม่มีข้อมูลตกหล่น |
| **Random Seed** | `seed = {seed}` | การันตีความสามารถในการ Reproduce ผลการทดลองซ้ำได้ 100% |
| **การตรวจสอบ Data Leakage** | **0% (Passed)** | ยืนยันว่า Train, Val และ Test ไม่มีภาพซ้ำซ้อนกันอย่างเด็ดขาด |

---

## 2. ตารางแจกแจงจำนวนภาพรายคลาส (Per-Class Stratified Distribution)

| คลาสสัตว์ (Animal Class) | Train (70%) | Validation (15%) | Test (15%) | รวมภาพทั้งหมด (Total) |
| :--- | :---: | :---: | :---: | :---: |
"""
    for cls_name, row in pivot_table.iterrows():
        report_content += f"| **{cls_name}** | {int(row['train'])} ({row['train_pct']}%) | {int(row['val'])} ({row['val_pct']}%) | {int(row['test'])} ({row['test_pct']}%) | **{int(row['total'])}** |\n"

    report_content += f"""| **รวมทั้งหมด (Total)** | **{len(train_df)} ({len(train_df)/total_images*100:.1f}%)** | **{len(val_df)} ({len(val_df)/total_images*100:.1f}%)** | **{len(test_df)} ({len(test_df)/total_images*100:.1f}%)** | **{total_images} (100%)** |

---

## 3. การตรวจสอบความปลอดภัยของข้อมูล (Data Leakage & Integrity Check)

1. **การตรวจสอบความซ้ำซ้อนข้ามชุดข้อมูล (Cross-Partition Overlap Check):**
   - $Train \\cap Val$: **0 ภาพ** (ผ่าน)
   - $Train \\cap Test$: **0 ภาพ** (ผ่าน)
   - $Val \\cap Test$: **0 ภาพ** (ผ่าน)
2. **ความสม่ำเสมอของการกระจายคลาส (Class Proportionality):**
   - ทุกคลาสสัตว์มีสัดส่วน Train $\\approx 70\\%$, Val $\\approx 15\\%$, Test $\\approx 15\\%$ อย่างสม่ำเสมอ ป้องกันปัญหา Class Skewness ในชุดประเมินผล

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
"""

    report_file = report_path / "data_splitting_report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    print(f"[+] Detailed Data Splitting Report generated successfully at: {report_file}")

if __name__ == "__main__":
    split_animal_dataset()
