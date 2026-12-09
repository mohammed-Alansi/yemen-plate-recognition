# pipeline.py — التشغيل الكامل: صورة ← كشف اللوحة ← قراءة الرقم
# الاستخدام:
#   python pipeline.py صورة.jpg
#   python pipeline.py مجلد_صور
#   python pipeline.py صورة.jpg --ocr easyocr   (لإجبار استخدام EasyOCR)
import os, sys, argparse, re
import cv2, numpy as np, torch
from PIL import Image
from ultralytics import YOLO
from train_ocr import CRNN, NUM_CLASSES, DEVICE, eval_tf, decode, crop_latin_row, crop_band

VEHICLES = [2, 3, 5, 7]   # car, motorcycle, bus, truck (أرقام COCO)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

plate_det = YOLO("plate_best.pt")
_vehicle_det = None
_ocr = None


def vehicle_det():
    global _vehicle_det
    if _vehicle_det is None:
        _vehicle_det = YOLO("yolo11n.pt")
    return _vehicle_det


# ---------- القراءة: CRNN إن وُجد، وإلا EasyOCR ----------
def load_ocr(backend="auto", weights="best_ocr.pt"):
    global _ocr
    if backend in ("auto", "crnn") and os.path.exists(weights):
        m = CRNN(NUM_CLASSES).to(DEVICE)
        m.load_state_dict(torch.load(weights, map_location=DEVICE))
        m.eval()
        _ocr = ("crnn", m)
    elif backend == "crnn":
        raise FileNotFoundError(f"{weights} غير موجود. درّب النموذج أولاً بـ train_ocr.py")
    else:
        import easyocr
        _ocr = ("easyocr", easyocr.Reader(["en"], gpu=torch.cuda.is_available()))
    print(f"[OCR] يستخدم: {_ocr[0]}")


@torch.no_grad()
def read_text(plate_bgr):
    pil = Image.fromarray(cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB))
    kind, m = _ocr
    if kind == "crnn":
        x = eval_tf(crop_band(pil.convert("L"))).unsqueeze(0).to(DEVICE)   # نفس قص التدريب
        return decode(m(x))[0]
    res = m.readtext(np.array(crop_latin_row(pil)), allowlist="0123456789", detail=1)
    res.sort(key=lambda r: r[0][0][0])
    parts = [re.sub(r"\D", "", r[1]) for r in res if re.sub(r"\D", "", r[1])]
    return "-".join(parts)


def clamp(x1, y1, x2, y2, W, H):
    return max(int(x1), 0), max(int(y1), 0), min(int(x2), W), min(int(y2), H)


def find_plates(img, return_vehicles=False):
    """يرجع قائمة صناديق لوحات بإحداثيات الصورة الكاملة: [(x1,y1,x2,y2,conf)]
    return_vehicles=True: يرجع أيضاً صناديق المركبات المكتشفة (للواجهة app.py)"""
    H, W = img.shape[:2]
    out, vehicles = [], []
    # 1) داخل كل مركبة (أدق في الصور البعيدة)
    for v in vehicle_det()(img, classes=VEHICLES, conf=0.4, verbose=False)[0].boxes:
        vx1, vy1, vx2, vy2 = clamp(*v.xyxy[0], W, H)
        vehicles.append((vx1, vy1, vx2, vy2, float(v.conf[0])))
        car = img[vy1:vy2, vx1:vx2]
        if car.size == 0:
            continue
        ps = plate_det(car, conf=0.4, verbose=False)[0].boxes
        if len(ps) == 0:
            continue
        b = ps[int(ps.conf.argmax())]
        px1, py1, px2, py2 = b.xyxy[0].tolist()
        out.append((*clamp(vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2, W, H), float(b.conf[0])))
    # 2) احتياط: كشف مباشر على الصورة كلها (صور قريبة أو مركبة غير مكتشفة)
    if not out:
        for b in plate_det(img, conf=0.4, verbose=False)[0].boxes:
            out.append((*clamp(*b.xyxy[0], W, H), float(b.conf[0])))
    return (out, vehicles) if return_vehicles else out


def draw_box(img, box, text, color=(0, 255, 0)):
    """صندوق ونص بحجم يتناسب مع الصورة (صور الجوال 4K كان نصها لا يُرى)"""
    x1, y1, x2, y2 = box[:4]
    s = max(img.shape[:2]) / 1000
    th = max(2, int(3 * s))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, th)
    if text:
        fs = 1.1 * s
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        ty = y1 - 10 if y1 - tht - 20 > 0 else y2 + tht + 20
        cv2.rectangle(img, (x1, ty - tht - 10), (x1 + tw + 12, ty + base), color, -1)
        cv2.putText(img, text, (x1 + 6, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th)


def run(image_path, out_dir="output"):
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"تعذر قراءة الصورة: {image_path}")
    name = os.path.splitext(os.path.basename(image_path))[0]
    vis = img.copy()
    found = []

    for i, (x1, y1, x2, y2, conf) in enumerate(find_plates(img)):
        plate = img[y1:y2, x1:x2]
        if plate.size == 0:
            continue
        path = os.path.join(out_dir, f"{name}_plate{i}.jpg")
        cv2.imwrite(path, plate)
        text = read_text(plate)
        found.append({"plate": i, "plate_text": text, "plate_conf": conf,
                      "box": [x1, y1, x2, y2], "file": path})
        draw_box(vis, (x1, y1, x2, y2), text or "?")
        print(f"{os.path.basename(image_path)} [{i}] {text}  (conf={conf:.2f})")

    cv2.imwrite(os.path.join(out_dir, f"{name}_result.jpg"), vis)
    if not found:
        print(f"{os.path.basename(image_path)}: No plate detected")
    return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="صورة أو مجلد صور")
    ap.add_argument("--ocr", default="auto", choices=["auto", "crnn", "easyocr"])
    ap.add_argument("--out", default="output")
    a = ap.parse_args()
    load_ocr(a.ocr)
    if os.path.isdir(a.source):
        for fn in sorted(os.listdir(a.source)):
            if fn.lower().endswith(IMG_EXT):
                run(os.path.join(a.source, fn), a.out)
    else:
        run(a.source, a.out)
