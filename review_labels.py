# review_labels.py — مراجعة وتصحيح labels.csv بسرعة صورةً صورة
# الاستخدام:  python review_labels.py dataset
#   Enter        = التسمية صحيحة
#   اكتب الرقم   = استبدال التسمية (مثال: 7-18894)
#   x            = استبعاد الصورة (لوحة غير مقروءة)
#   q            = حفظ وخروج (يمكنك المتابعة لاحقاً من حيث توقفت)
import os, sys, csv, re
import cv2

root = sys.argv[1] if len(sys.argv) > 1 else "dataset"
csv_path = os.path.join(root, "labels.csv")
img_dir = os.path.join(root, "images")

with open(csv_path, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    r.setdefault("reviewed", "")
    r["reviewed"] = r.get("reviewed") or ""


def save():
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "text", "reviewed"])
        w.writeheader(); w.writerows(rows)


todo = [r for r in rows if r["reviewed"] != "1"]
print(f"المتبقي للمراجعة: {len(todo)} من {len(rows)}")
for k, r in enumerate(todo, 1):
    img = cv2.imread(os.path.join(img_dir, r["filename"]))
    if img is None:
        r["text"], r["reviewed"] = "", "1"; continue
    h, w = img.shape[:2]
    big = cv2.resize(img, (480, max(int(480 * h / w), 1)))
    H = big.shape[0]
    cv2.rectangle(big, (int(.04 * 480), int(.66 * H)), (int(.95 * 480), int(.95 * H)), (0, 0, 255), 1)
    cv2.imshow("plate (red = area read by model)", big)
    cv2.waitKey(1)
    ans = input(f"[{k}/{len(todo)}] {r['filename']}  الحالي: '{r['text']}'  > ").strip()
    if ans.lower() == "q":
        break
    if ans.lower() == "x":
        r["text"] = ""
    elif ans:
        ans = ans.replace(" ", "")
        if not re.fullmatch(r"[0-9-]+", ans):
            print("  أرقام و - فقط. تُركت التسمية بدون مراجعة."); continue
        r["text"] = ans
    r["reviewed"] = "1"
    if k % 10 == 0:
        save()

save(); cv2.destroyAllWindows()
done = sum(r["reviewed"] == "1" and r["text"] != "" for r in rows)
print(f"تم الحفظ. لوحات مراجَعة وصالحة للتدريب: {done}")
