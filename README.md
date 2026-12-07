# التعرف على لوحات المركبات اليمنية (Yemeni ALPR)

مشروع Computer Vision: قراءة رقم لوحة المركبة من الصورة وتحويله إلى نص.

## المعمارية
صورة ← YOLOv8 (كشف اللوحة) ← قص اللوحة ← CRNN + CTC (قراءة الرقم) ← نص

## الملفات
- `crop_plates.py`: قص اللوحات من صور المركبات
- `make_labels.py`: توليد تسميات مبدئية
- `train_ocr.py`: تدريب نموذج القراءة
- `pipeline.py`: التشغيل الكامل
- `plate_best.pt`: نموذج كشف اللوحة

## التشغيل
```
pip install -r requirements.txt

# 1) تجهيز البيانات
python crop_plates.py <مجلد صور المركبات>
python make_labels.py dataset
python review_labels.py dataset        # مراجعة التسميات يدوياً

# 2) تدريب نموذج القراءة
python train_ocr.py --data dataset --epochs 60

# 3) التشغيل (يستخدم best_ocr.pt إن وُجد، وإلا EasyOCR)
python pipeline.py <صورة أو مجلد>
```
النتائج في مجلد `output/`: صورة كل لوحة، وصورة مُعلَّمة بالصندوق والرقم.

## الحالة
نموذج الكشف جاهز. نموذج القراءة: CRNN + CTC، مع EasyOCR كبديل احتياطي.
