# รายงานขั้นตอนการเตรียมและประมวลผลรูปภาพ (Image Preprocessing Report)

**ชื่อชุดข้อมูล:** Animal Dataset (`likhon148/animal-data`)  
**เป้าหมาย:** ปรับสภาพและแปลงรูปภาพให้อยู่ในมาตรฐานที่พร้อมสำหรับการนำไป Train โมเดล Deep Learning (Computer Vision) ได้อย่างมีประสิทธิภาพสูงสุด

---

## 1. ข้อมูลสรุปผลการ Preprocess (Preprocessing Summary)

| รายการ | การตั้งค่า / ผลลัพธ์ | วัตถุประสงค์และเหตุผล |
| :--- | :--- | :--- |
| **จำนวนรูปภาพที่ประมวลผล (Total Images)** | **1,944** รูป | ครบถ้วนทั้ง 15 หมวดหมู่ |
| **ขนาดมิติภาพมาตรฐาน (Target Resolution)** | **$224 \times 224$ pixels** | รองรับ Backbone มาตรฐาน (ResNet, MobileNet, ViT, EfficientNet) |
| **ระบบสี (Color Space Standard)** | **RGB (3 Channels)** | บังคับแปลงภาพทุกรูปเป็น 3 ช่องสัญญาณ ป้องกัน Error จาก Grayscale/RGBA |
| **อัลกอริทึม Resampling** | **Lanczos / Bicubic** | ให้ภาพคมชัดสูงสุด ลด Aliasing Artifacts |
| **การปรับสเกลพิกเซล (Pixel Scaling)** | **$[0.0, 1.0]$ Float32** | ลดปัญหา Exploding Gradients ระหว่างการคำนวณ |
| **การทำ Normalization** | **ImageNet Z-Score (Mean & Std)** | $\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$ |
| **โฟลเดอร์ผลลัพธ์ (Output Directory)** | `data/processed/` | แยกหมวดหมู่อย่างเป็นระเบียบ และถูก Ignore ใน Git |

---

## 2. ขั้นตอนและสถาปัตยกรรมของ Preprocessing Pipeline

```mermaid
graph TD
    Raw["Raw Image (.jpg, .png, etc.)"] --> Load["1. Load Image (PIL)"]
    Load --> Convert["2. Color Conversion (.convert('RGB'))"]
    Convert --> Resize["3. High-Quality Resize (224x224, Lanczos)"]
    Resize --> Choice{"Is Training Phase?"}
    Choice -- "Yes (Train Set)" --> Aug["4. Animal-tailored Data Augmentation"]
    Choice -- "No (Val/Test Set)" --> Scale["5. Scale to [0, 1] Float32"]
    Aug --> Scale
    Scale --> Norm["6. ImageNet Z-Score Normalization"]
    Norm --> Tensor["7. Tensor Ready for Model Input (C, H, W)"]
```

---

## 3. รายละเอียดการทำ Data Augmentation สำหรับชุดข้อมูลสัตว์

เนื่องจากการจำแนกภาพสัตว์ในธรรมชาติมีความแปรผันตามมุมมอง แสง และระยะทาง จึงได้ออกแบบ Augmentation Pipeline เฉพาะทางดังนี้:

| เทคนิค Augmentation | พารามิเตอร์ (Parameters) | เหตุผลและความสำคัญต่อข้อมูลภาพสัตว์ |
| :--- | :--- | :--- |
| **Random Horizontal Flip** | Probability = $0.5$ ($50\%$) | สัตว์สามารถหันซ้ายหรือหันขวาได้ตามธรรมชาติโดยไม่เปลี่ยนความหมายของคลาส |
| **Random Small Rotation** | $\pm 15^\circ$ (Bilinear) | เลียนแบบการเอียงหัวหรือมุมกล้องเล็กน้อย หลีกเลี่ยงการหมุนรุนแรงที่ทำให้สัตว์กลับหัวผิดธรรมชาติ |
| **Color Jitter (Brightness)** | Factor $\pm 15\%$ ($0.85 - 1.15$) | เลียนแบบสภาพแสงแดด เงา และความมืด/สว่างในป่า |
| **Color Jitter (Contrast & Saturation)** | Factor $\pm 15\%$ ($0.85 - 1.15$) | รองรับความแตกต่างของเซนเซอร์กล้องและสภาพแวดล้อมทางธรรมชาติ |

---

## 4. โครงสร้างคลาสและการเรียกใช้งานใน Code (`AnimalImagePreprocessor`)

ได้พัฒนาคลาส `AnimalImagePreprocessor` ใน [src/preprocess.py](file:///c:/Users/guype/OneDrive/Desktop/Projectnew/src/preprocess.py) ซึ่งสามารถ Import ไปใช้งานกับ PyTorch `Dataset` หรือ Training Script อื่นๆ ได้ทันที:

```python
from src.preprocess import AnimalImagePreprocessor

# สร้าง instance สำหรับเตรียมข้อมูล
preprocessor = AnimalImagePreprocessor(target_size=(224, 224), normalize_mode="imagenet")

# โหลดและ Preprocess ภาพเดี่ยวพร้อม Normalization
processed_pil, tensor = preprocessor.process_image("data/raw/Lion/lion_1.jpg", augment=True)
print("Processed Tensor Shape:", tensor.shape) # (224, 224, 3)
```

---

## 5. สรุปความพร้อมในการนำไปใช้งาน (Readiness)

- ชุดข้อมูลภาพทั้ง 1,944 ภาพได้รับการ standardize ให้อยู่ในรูปแบบ $224 \times 224$ RGB ในโฟลเดอร์ `data/processed/`
- พร้อมสำหรับการนำไปแบ่งชุดข้อมูล **Train / Validation / Test Splitting** ในขั้นตอนถัดไป
