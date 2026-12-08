# fix_labels.py — تصحيح التسميات بمساعدة النموذج
# يقرأ النموذج كل الصور، ويعرض لك فقط الصور التي يختلف فيها ما قرأه عن التسمية،
# مرتبة من الأكثر ثقة: ثقة عالية + اختلاف = غالباً التسمية هي الخاطئة.
#
# الاستخدام:  python fix_labels.py            (dataset و best_ocr.pt افتراضياً)
# المفاتيح تُضغط في نافذة الصورة (وليس التيرمنال):
#   Enter              = التسمية صحيحة (النموذج أخطأ)
#   Space              = قراءة النموذج هي الصحيحة
#   اكتب الرقم + Enter = تسمية جديدة (مثال: 2-159305)
#   x أو Tab           = استبعاد الصورة (غير مقروءة)
#   Esc أو q           = حفظ وخروج — عند التشغيل التالي تكمل من حيث توقفت
# نسخة احتياطية من التسميات الأصلية تُحفظ مرة واحدة في dataset/labels_backup.csv
import os, sys, csv, re, shutil, argparse
import numpy as np, cv2, torch
from PIL import Image
import train_ocr as T

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset")
ap.add_argument("--weights", default="best_ocr.pt")
a = ap.parse_args()

csv_path = os.path.join(a.data, "labels.csv")
with open(csv_path, encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fields = list(reader.fieldnames)
    rows = list(reader)
if "reviewed" not in fields:
    fields.append("reviewed")
for r in rows:
    r["reviewed"] = r.get("reviewed") or ""


def save():
    backup = os.path.join(a.data, "labels_backup.csv")
    if not os.path.exists(backup):
        shutil.copy(csv_path, backup)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def load(r):
    img = Image.open(os.path.join(a.data, r["split"], r["file"])).convert("L")
    return T.fix_orient(img, r.get("orient") or "N")


# ---- النموذج يقرأ كل الصور ----
model = T.CRNN(T.NUM_CLASSES).to(T.DEVICE)
model.load_state_dict(torch.load(a.weights, map_location=T.DEVICE)); model.eval()
todo = [r for r in rows if r["status"] == "ok" and r["reviewed"] != "1"
        and os.path.exists(os.path.join(a.data, r["split"], r["file"]))]
print(f"النموذج يقرأ {len(todo)} صورة...")
cands = []
with torch.no_grad():
    for i, r in enumerate(todo, 1):
        logp = model(T.eval_tf(T.crop_band(load(r))).unsqueeze(0).to(T.DEVICE))
        pred = T.decode(logp)[0]
        conf = float(logp.exp().max(2).values.min())   # أضعف حرف = ثقة القراءة كلها
        if pred != r["text"].strip():
            cands.append((conf, pred, r))
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
cands.sort(key=lambda c: -c[0])
print(f"\nاختلافات للمراجعة: {len(cands)}")

# ---- المراجعة: الإدخال من النافذة نفسها ----
# (input() في التيرمنال يجمّد نافذة OpenCV في Windows فتظهر "لا يستجيب")
# المفاتيح تعمل بأي لغة لوحة مفاتيح: الأرقام و - و Enter و Space و Esc و Backspace
WIN = "fix labels"
cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HELP = ["Enter = label OK   Space = model OK   x/Tab = unreadable",
        "type digits + Enter = new label   Backspace = delete   Esc/q = save & quit"]


def render(k, conf, pred, r, typed):
    img = np.array(load(r).convert("RGB"))[:, :, ::-1]
    h, w = img.shape[:2]
    big = cv2.resize(img, (640, max(int(640 * h / w), 1)), interpolation=cv2.INTER_CUBIC)
    bar = np.full((150, 640, 3), 255, np.uint8)
    cv2.putText(bar, f"[{k}/{len(cands)}]", (520, 28), FONT, 0.6, (90, 90, 90), 1)
    cv2.putText(bar, f"label: {r['text']}", (10, 30), FONT, 0.9, (0, 0, 200), 2)
    cv2.putText(bar, f"model: {pred}  ({conf:.0%})", (10, 65), FONT, 0.9, (0, 140, 0), 2)
    cv2.putText(bar, f"new:   {typed}_", (10, 100), FONT, 0.9, (200, 0, 0), 2)
    cv2.putText(bar, HELP[0], (10, 124), FONT, 0.45, (60, 60, 60), 1)
    cv2.putText(bar, HELP[1], (10, 142), FONT, 0.45, (60, 60, 60), 1)
    cv2.imshow(WIN, np.vstack([bar, big]))


print("راجع في نافذة الصورة (fix labels). اضغط على النافذة أولاً حتى تستقبل المفاتيح.")
changed, quit_ = 0, False
for k, (conf, pred, r) in enumerate(cands, 1):
    typed, action = "", None
    render(k, conf, pred, r, typed)
    while action is None:
        key = cv2.waitKey(50)
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:   # أُغلقت النافذة
            action = "quit"; break
        if key == -1:
            continue
        key &= 0xFF
        ch = chr(key) if 32 <= key < 127 else ""
        if key in (27,) or ch in ("q", "Q"):
            action = "quit"
        elif key == 13:
            if not typed:
                action = "keep"
            elif re.fullmatch(r"\d{1,2}-\d{1,7}", typed):
                action = "new"
            else:
                typed = ""   # صيغة خاطئة: امسح وأعد الكتابة
        elif key == 32:
            action = "model"
        elif key == 9 or ch in ("x", "X"):
            action = "skip"
        elif key == 8:
            typed = typed[:-1]
        elif ch.isdigit() or ch == "-":
            typed += ch
        render(k, conf, pred, r, typed)
    if action == "quit":
        break
    old = r["text"]
    if action == "model":
        r["text"] = pred; changed += 1
    elif action == "skip":
        r["status"] = "skip"; changed += 1
    elif action == "new":
        r["text"] = typed; changed += 1
    r["reviewed"] = "1"
    print(f"[{k}/{len(cands)}] {old} -> {r['text'] if r['status'] == 'ok' else 'مستبعدة'}")
    if k % 10 == 0:
        save()

save(); cv2.destroyAllWindows()
print(f"\nتم الحفظ. عدّلت {changed} تسمية. أعد التدريب (المرحلة 2) لتستفيد من التصحيحات.")
