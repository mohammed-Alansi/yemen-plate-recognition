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
pip install torch torchvision ultralytics opencv-python pillow easyocr
python crop_plates.py <مجلد الصور>
python make_labels.py dataset
python train_ocr.py --data dataset --epochs 60
python pipeline.py

## الحالة
قيد التطوير: نموذج الكشف جاهز، وجارٍ تجهيز بيانات تدريب نموذج القراءة.