# pipeline.py
import os, cv2, torch
from PIL import Image
from ultralytics import YOLO
from train_ocr import CRNN, NUM_CLASSES, DEVICE, eval_tf, decode, crop_latin_row

VEHICLES = [2, 3, 5, 7]   # car, motorcycle, bus, truck (أرقام COCO)

vehicle_det = YOLO("yolo11n.pt")
plate_det = YOLO("plate_best.pt")          # نموذج كشف اللوحة الخاص بك
ocr = CRNN(NUM_CLASSES).to(DEVICE)
ocr.load_state_dict(torch.load("best_ocr.pt", map_location=DEVICE))
ocr.eval()

@torch.no_grad()
def read_text(plate_bgr):
    pil = Image.fromarray(cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)).convert("L")
    x = eval_tf(crop_latin_row(pil)).unsqueeze(0).to(DEVICE)
    return decode(ocr(x))[0]

def run(image_path, out_dir="ai_engine/output"):
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"تعذر قراءة الصورة: {image_path}")
    H, W = img.shape[:2]
    found = []

    vehicles = vehicle_det(img, classes=VEHICLES, conf=0.4, verbose=False)[0].boxes
    for i, v in enumerate(vehicles):
        x1, y1, x2, y2 = map(int, v.xyxy[0])
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        car = img[y1:y2, x1:x2]

        plates = plate_det(car, conf=0.4, verbose=False)[0].boxes
        if len(plates) == 0:
            continue
        b = plates[int(plates.conf.argmax())]          # أعلى ثقة
        px1, py1, px2, py2 = map(int, b.xyxy[0])
        plate = car[py1:py2, px1:px2]

        name = os.path.splitext(os.path.basename(image_path))[0]
        path = os.path.join(out_dir, f"{name}_plate{i}.jpg")
        cv2.imwrite(path, plate)

        text = read_text(plate)
        found.append({"vehicle": i, "plate_text": text,
            "plate_conf": float(b.conf[0]), "file": path})
        print(f"[{i}] {text}  (conf={float(b.conf[0]):.2f}) -> {path}")

    if not found:
        print("No plate detected")
    return found

if __name__ == "__main__":
    run("ai_engine/test_images/car.jpg")