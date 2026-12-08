# synth_plates.py — توليد لوحات يمنية اصطناعية لتدريب OCR
# السبب: البيانات الحقيقية فيها ~280 لوحة مختلفة فقط في train، فيحفظها النموذج
# بدل أن يتعلم شكل كل رقم. اللوحات الاصطناعية بأرقام عشوائية تعلّمه الأرقام نفسها.
#
# التخطيط (مأخوذ من صور dataset):
#   ┌───────────────────────────────┐
#   │      اليمن - خصوصي             │  شريط علوي
#   ├─────┬─────────────────────────┤
#   │  ٦  │        ٢١٨٢٠            │  أرقام عربية
#   │  6  │        21820            │  أرقام لاتينية  ← ما يقرؤه النموذج
#   └─────┴─────────────────────────┘
#   المربع الأيسر = رقم المحافظة، الأيمن = رقم اللوحة. التسمية: "6-21820"
#
# الاستخدام:  python synth_plates.py --n 5000 --out dataset_synth
import os, csv, random, argparse, io
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONTS = "C:/Windows/Fonts"
# الأرقام اللاتينية في اللوحات الحقيقية رفيعة نسبياً ومتباعدة → الخطوط العادية أرجح
LATIN_FONTS = [("arial.ttf", 4), ("bahnschrift.ttf", 4), ("ARIALN.TTF", 3), ("tahoma.ttf", 3),
               ("segoeui.ttf", 2), ("arialbd.ttf", 1), ("ARIALNB.TTF", 1)]
ARABIC_FONTS = ["arialbd.ttf", "tahomabd.ttf", "arial.ttf", "tahoma.ttf"]
AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
HEADERS = ["اليمن - خصوصي", "اليمن - أجرة", "اليمن - نقل"]
# (لون الخلفية، لون الكتابة) — أزرق خصوصي، أصفر أجرة، أحمر نقل، مع تنويع
COLORS = [((60, 150, 210), (20, 20, 30)), ((110, 180, 230), (15, 15, 25)),
          ((230, 200, 60), (20, 20, 20)), ((200, 60, 60), (20, 15, 15)),
          ((70, 190, 170), (15, 25, 25)), ((210, 215, 220), (20, 20, 20))]

# توزيع رقم المحافظة وطول الرقم ≈ ما في dataset الحقيقي
GOV = [("1", 30), ("2", 27), ("3", 5), ("4", 3), ("5", 4), ("6", 4), ("7", 5), ("8", 2), ("9", 2)] + \
      [(str(g), 1) for g in (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)]
LEN = [(4, 8), (5, 45), (6, 45), (3, 2)]


def wchoice(pairs):
    vals, w = zip(*pairs)
    return random.choices(vals, weights=w)[0]


def font(name, size):
    return ImageFont.truetype(os.path.join(FONTS, name), size)


def fit_text(draw, text, fname, box_w, box_h):
    """أكبر خط يدخل النص في الصندوق"""
    size = int(box_h * 1.2)
    while size > 6:
        f = font(fname, size)
        l, t, r, b = draw.textbbox((0, 0), text, font=f)
        if r - l <= box_w and b - t <= box_h:
            return f, (l, t, r, b)
        size -= 1
    f = font(fname, 6)
    return f, draw.textbbox((0, 0), text, font=f)


def draw_centered(draw, text, fname, box, color, fill_w=0.9, fill_h=0.9):
    x1, y1, x2, y2 = box
    bw, bh = (x2 - x1) * fill_w, (y2 - y1) * fill_h
    f, (l, t, r, b) = fit_text(draw, text, fname, bw, bh)
    x = x1 + (x2 - x1 - (r - l)) / 2 - l
    y = y1 + (y2 - y1 - (b - t)) / 2 - t
    draw.text((x, y), text, font=f, fill=color)


def draw_spaced(draw, text, fname, box, color, fill_w, fill_h, spacing):
    """يرسم الأرقام واحداً واحداً بمسافة بينها (spacing × عرض الرقم) ويوسّطها في الصندوق"""
    x1, y1, x2, y2 = box
    bw, bh = (x2 - x1) * fill_w, (y2 - y1) * fill_h
    size = int(bh * 1.3)
    while size > 6:
        f = font(fname, size)
        boxes = [draw.textbbox((0, 0), c, font=f) for c in text]
        cw = [b[2] - b[0] for b in boxes]
        gap = spacing * max(cw)
        total = sum(cw) + gap * (len(text) - 1)
        top = min(b[1] for b in boxes); bot = max(b[3] for b in boxes)
        if total <= bw and bot - top <= bh:
            break
        size -= 1
    x = x1 + (x2 - x1 - total) / 2
    y = y1 + (y2 - y1 - (bot - top)) / 2 - top
    for c, b, w in zip(text, boxes, cw):
        draw.text((x - b[0], y), c, font=f, fill=color)
        x += w + gap


def make_plate():
    gov = wchoice(GOV)
    n = wchoice(LEN)
    first = random.choices("123456789", weights=[35, 20, 6, 7, 8, 5, 3, 4, 4])[0]
    num = first + "".join(random.choice("0123456789") for _ in range(n - 1))
    label = f"{gov}-{num}"

    W = random.randint(420, 520); H = int(W / random.uniform(2.6, 3.3))
    bg, fg = random.choice(COLORS)
    jitter = lambda c: tuple(int(np.clip(v + random.randint(-25, 25), 0, 255)) for v in c)
    bg, fg = jitter(bg), jitter(fg)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    lw = max(2, H // 50)
    pad = int(H * 0.05)
    d.rectangle((pad, pad, W - pad, H - pad), outline=fg, width=lw)            # الإطار
    head_b = int(H * random.uniform(0.24, 0.32))
    d.line((pad, head_b, W - pad, head_b), fill=fg, width=lw)                 # تحت الشريط العلوي
    split_x = int(W * random.uniform(0.17, 0.23))
    d.line((split_x, head_b, split_x, H - pad), fill=fg, width=lw)            # بين المربعين
    # الشريط العلوي: Pillow بدون raqm لا يشبّك العربية، فنعكس الحروف — شكل تقريبي يكفي
    # لأنه فوق المنطقة التي يقرؤها النموذج (crop_band يبدأ من 40%)
    draw_centered(d, random.choice(HEADERS)[::-1], random.choice(ARABIC_FONTS),
                  (pad, pad, W - pad, head_b), fg, 0.6, 0.75)
    mid = head_b + (H - pad - head_b) * random.uniform(0.47, 0.55)
    lf, af = wchoice(LATIN_FONTS), random.choice(ARABIC_FONTS)
    # المربع الأيسر: المحافظة
    draw_centered(d, gov.translate(AR_DIGITS), af, (pad, head_b, split_x, mid), fg, 0.7, 0.8)
    draw_spaced(d, gov, lf, (pad, mid, split_x, H - pad), fg, 0.6, random.uniform(0.55, 0.75), 0.15)
    # المربع الأيمن: رقم اللوحة
    draw_centered(d, num.translate(AR_DIGITS), af, (split_x, head_b, W - pad, mid), fg,
                  random.uniform(0.6, 0.85), 0.85)
    draw_spaced(d, num, lf, (split_x, mid, W - pad, H - pad), fg,
                random.uniform(0.5, 0.8), random.uniform(0.55, 0.75), random.uniform(0.05, 0.45))
    # مسامير/نقاط صغيرة كما في اللوحات الحقيقية
    for _ in range(random.randint(0, 3)):
        cx, cy = random.randint(pad, W - pad), random.choice([head_b + 6, H - pad - 6])
        d.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=(200, 200, 200))
    return img, label


def degrade(img):
    """يجعل اللوحة النظيفة تشبه صور dataset: خلفية حولها، ميلان، منظور، صغر، ضبابية، JPEG"""
    W, H = img.size
    # خلفية (جزء من سيارة) حول اللوحة — الصور الحقيقية مقصوصة بشكل غير محكم
    mx, my = int(W * random.uniform(0, 0.15)), int(H * random.uniform(0, 0.25))
    base = np.random.randint(0, 255, 3)
    canvas = Image.new("RGB", (W + 2 * mx, H + 2 * my), tuple(int(v) for v in base))
    noise = np.random.normal(0, random.uniform(5, 40), (canvas.height, canvas.width, 1))
    canvas = Image.fromarray(np.clip(np.asarray(canvas, float) + noise, 0, 255).astype("uint8"))
    canvas.paste(img, (mx, my))
    # منظور + دوران خفيف
    cw, ch = canvas.size
    k = random.uniform(0, 0.08)
    src = [(0, 0), (cw, 0), (cw, ch), (0, ch)]
    dst = [(x + random.uniform(-k, k) * cw, y + random.uniform(-k, k) * ch) for x, y in src]
    canvas = canvas.transform((cw, ch), Image.PERSPECTIVE, _persp_coeffs(dst, src), Image.BILINEAR)
    canvas = canvas.rotate(random.uniform(-6, 6), Image.BILINEAR, expand=False,
                           fillcolor=tuple(int(v) for v in base))
    # تصغير لحجم الصور الحقيقية (عرض ~90–350px) ثم ضبابية وضوضاء وإضاءة
    tw = int(random.choice([random.uniform(80, 160), random.uniform(160, 350)]))
    canvas = canvas.resize((tw, max(int(tw * ch / cw), 12)), Image.BILINEAR)
    if random.random() < 0.6:
        # الضبابية تتناسب مع الحجم: صورة صغيرة + ضبابية قوية = أرقام لا تُقرأ أصلاً
        canvas = canvas.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.8) * tw / 150))
    a = np.asarray(canvas, float) * random.uniform(0.5, 1.3) + random.uniform(-40, 40)
    a += np.random.normal(0, random.uniform(0, 10), a.shape)
    if random.random() < 0.3:   # لمعان/ظل متدرج
        g = np.linspace(random.uniform(-60, 60), random.uniform(-60, 60), a.shape[1])[None, :, None]
        a += g
    canvas = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    buf = io.BytesIO(); canvas.save(buf, "JPEG", quality=random.randint(30, 90))
    return Image.open(buf).convert("RGB")


def _persp_coeffs(src, dst):
    A, B = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        B += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--out", default="dataset_synth")
    ap.add_argument("--seed", type=int, default=0)
    # --clean: لوحات واضحة بلا تشويه للمرحلة الأولى. النموذج لا يتعلم من اللوحات
    # المشوّهة وهو لا يعرف شكل الأرقام بعد (يعلق عند loss≈2)، أما النظيفة فيتعلمها
    # خلال ~300 خطوة، وبعدها يتعلم المشوّهة والحقيقية بسهولة
    ap.add_argument("--clean", action="store_true")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    rows = []
    for i in range(a.n):
        img, label = make_plate()
        fn = f"synth_{i:05d}.jpg"
        if a.clean:
            tw = random.randint(200, 350)
            img = img.resize((tw, int(tw * img.height / img.width)), Image.BILINEAR)
        else:
            img = degrade(img)
        img.save(os.path.join(a.out, "images", fn), quality=95)
        rows.append({"filename": fn, "text": label})
    with open(os.path.join(a.out, "labels.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "text"]); w.writeheader(); w.writerows(rows)
    print(f"تم توليد {a.n} لوحة في {a.out}")
