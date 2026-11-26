# crop_plates.py — يقص كل اللوحات من مجلد صورك الأصلية إلى dataset/images
# الاستخدام:  python crop_plates.py "مجلد_الصور_الأصلية"
import os, sys, cv2
from ultralytics import YOLO

src = sys.argv[1]
dst = "dataset/images"
os.makedirs(dst, exist_ok=True)
det = YOLO("plate_best.pt")

n = 0
for fn in sorted(os.listdir(src)):
    img = cv2.imread(os.path.join(src, fn))
    if img is None:
        continue
    H, W = img.shape[:2]
    for k, b in enumerate(det(img, conf=0.4, verbose=False)[0].boxes):
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        crop = img[max(y1, 0):min(y2, H), max(x1, 0):min(x2, W)]
        if crop.size == 0:
            continue
        cv2.imwrite(os.path.join(dst, f"{os.path.splitext(fn)[0]}_p{k}.jpg"), crop)
        n += 1
print(f"تم حفظ {n} لوحة في {dst}")
