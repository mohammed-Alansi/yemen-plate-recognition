# make_labels.py — يولّد labels.csv مبدئياً بـ EasyOCR لتصححه يدوياً
import os, csv, sys, re
from PIL import Image
import numpy as np, easyocr
from train_ocr import crop_latin_row

root = sys.argv[1] if len(sys.argv) > 1 else "dataset"
img_dir = os.path.join(root, "images")
os.makedirs("preview", exist_ok=True)
reader = easyocr.Reader(["en"], gpu=False)

rows = []
for i, fn in enumerate(sorted(os.listdir(img_dir))):
    img = Image.open(os.path.join(img_dir, fn)).convert("RGB")
    crop = crop_latin_row(img)
    if i < 20:
        crop.save(os.path.join("preview", fn))
    res = reader.readtext(np.array(crop), allowlist="0123456789", detail=1)
    res.sort(key=lambda r: r[0][0][0])
    parts = [re.sub(r"\D", "", r[1]) for r in res if re.sub(r"\D", "", r[1])]
    rows.append((fn, "-".join(parts)))

with open(os.path.join(root, "labels.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["filename", "text"]); w.writerows(rows)
print(f"تم: {len(rows)} صورة. افتح labels.csv وصحّح الأخطاء (الصيغة: 7-18894)")
