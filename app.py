# app.py — واجهة تعرض مراحل قراءة اللوحة خطوة بخطوة
# الاستخدام:  python app.py   ثم تفتح الواجهة في المتصفح تلقائياً (http://127.0.0.1:7860)
#
# المراحل: الصورة الأصلية ← كشف المركبة واللوحة ← قص اللوحة ← مدخل النموذج
#          ← كيف قرأ النموذج (CTC عموداً عموداً) ← النتيجة النهائية
import os, glob, time
import cv2, numpy as np, torch, gradio as gr
from PIL import Image
import pipeline as P
from train_ocr import eval_tf, crop_band, decode, BAND_TOP, idx2char, BLANK

P.load_ocr("crnn")
MODEL = P._ocr[1]
P.vehicle_det()   # تحميل كاشف المركبات مسبقاً حتى لا تتأخر أول قراءة

STEPS = ["استلام الصورة", "كشف المركبة واللوحة (YOLO)", "قص اللوحة",
         "تجهيز المدخل وتشغيل نموذج القراءة (CRNN)", "فك ترميز CTC إلى أرقام", "النتيجة النهائية"]


def rgb(bgr, max_side=1280):
    h, w = bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def status_html(done, running=None, times=None):
    rows = []
    for i, name in enumerate(STEPS):
        if i < done:
            icon, color = "✅", "#1a7f37"
        elif i == running:
            icon, color = "⏳", "#9a6700"
        else:
            icon, color = "⬜", "#8c959f"
        t = f" <span style='color:#8c959f'>({times[i]:.2f} ث)</span>" if times and i in times else ""
        rows.append(f"<div style='color:{color};padding:3px 0'>{icon} {i + 1}. {name}{t}</div>")
    return f"<div dir='rtl' style='font-size:16px'>{''.join(rows)}</div>"


@torch.no_grad()
def read_plate(crop_bgr):
    """يرجع (النص، الثقة، صورة مدخل النموذج، logp)"""
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).convert("L")
    x = eval_tf(crop_band(pil)).unsqueeze(0).to(P.DEVICE)
    logp = MODEL(x)                       # (T=32, 1, 12)
    text = decode(logp)[0]
    conf_t, idx_t = logp[:, 0].exp().max(1)
    chars = idx_t != BLANK
    conf = float(conf_t[chars].min()) if chars.any() else 0.0   # أضعف حرف
    inp = ((x[0, 0].cpu().numpy() * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    return text, conf, inp, logp[:, 0].cpu()


def crop_vis(crop):
    """اللوحة المقصوصة مع تحديد المنطقة التي يقرؤها النموذج (من BAND_TOP إلى الأسفل)"""
    h, w = crop.shape[:2]
    big = cv2.resize(crop, (640, max(int(640 * h / w), 1)), interpolation=cv2.INTER_CUBIC)
    H = big.shape[0]
    y = int(BAND_TOP * H)
    shade = big.copy()
    shade[:y] = (shade[:y] * 0.35).astype(np.uint8)          # تعتيم الجزء الذي لا يُقرأ
    cv2.rectangle(shade, (2, y), (637, H - 2), (0, 0, 255), 3)
    return shade


def ctc_vis(inp, logp):
    """مدخل النموذج مقسوماً إلى 32 عموداً: ماذا أخرج كل عمود، وكيف يتكوّن النص"""
    T = logp.shape[0]
    Wd, Hd = 1024, 256
    base = cv2.cvtColor(cv2.resize(inp, (Wd, Hd), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    strip = np.full((120, Wd, 3), 255, np.uint8)
    probs = logp.exp()
    conf, idx = probs.max(1)
    cw = Wd / T
    prev = BLANK
    for t in range(T):
        x0, x1 = int(t * cw), int((t + 1) * cw)
        k, c = int(idx[t]), float(conf[t])
        cv2.line(base, (x0, 0), (x0, Hd), (200, 200, 200), 1)
        if k == BLANK:
            cv2.putText(strip, "_", (x0 + 9, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (190, 190, 190), 2)
        else:
            new = k != prev
            color = (0, 160, 0) if new else (0, 140, 255)      # أخضر: حرف جديد، برتقالي: تكرار يُدمج
            ov = base.copy()
            cv2.rectangle(ov, (x0, 0), (x1, Hd), color, -1)
            base = cv2.addWeighted(ov, 0.25, base, 0.75, 0)
            cv2.putText(strip, idx2char[k], (x0 + 7, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
        bh = int(c * 45)                                        # ثقة العمود
        cv2.rectangle(strip, (x0 + 4, 112 - bh), (x1 - 4, 112), (210, 160, 60), -1)
        prev = k
    cv2.putText(strip, "confidence", (Wd - 120, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    return cv2.cvtColor(np.vstack([base, strip]), cv2.COLOR_BGR2RGB)


def result_html(plates_read, total_time):
    if not plates_read:
        return ("<div dir='rtl' style='font-size:22px;color:#cf222e;padding:20px'>"
                "لم يُكتشف أي لوحة في الصورة</div>")
    cards = []
    for text, conf, det_conf in plates_read:
        gov, _, num = text.partition("-") if "-" in text else ("?", "", text)
        color = "#1a7f37" if conf >= 0.8 else "#9a6700" if conf >= 0.5 else "#cf222e"
        cards.append(f"""
        <div style='display:flex;align-items:center;gap:24px;margin:10px 0'>
          <div style='display:flex;border:4px solid #222;border-radius:10px;background:#7ec3ec;
                      font:bold 46px monospace;color:#111;direction:ltr'>
            <div style='padding:8px 18px;border-right:4px solid #222'>{gov or '?'}</div>
            <div style='padding:8px 22px;letter-spacing:4px'>{num or '?'}</div>
          </div>
          <div style='font-size:17px;line-height:1.8'>
            المحافظة: <b>{gov}</b><br>الرقم: <b>{num}</b><br>
            ثقة القراءة: <b style='color:{color}'>{conf:.0%}</b> ·
            ثقة كشف اللوحة: <b>{det_conf:.0%}</b>
          </div>
        </div>""")
    return (f"<div dir='rtl'><div style='font-size:15px;color:#57606a'>النص المقروء "
            f"(المحافظة-الرقم): <b style='direction:ltr;display:inline-block'>"
            f"{' , '.join(p[0] for p in plates_read)}</b> · الزمن الكلي {total_time:.2f} ثانية</div>"
            f"{''.join(cards)}</div>")


def process(img):
    if img is None:
        raise gr.Error("ارفع صورة مركبة أولاً")
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    t_all = time.time()
    times = {0: 0.0}
    o = {"orig": rgb(bgr), "det": None, "crop": None, "inp": None, "ctc": None, "final": None, "res": ""}
    out = lambda done, run: (status_html(done, run, times), o["orig"], o["det"], o["crop"],
                             o["inp"], o["ctc"], o["final"], o["res"])
    yield out(1, 1)

    # 2) كشف المركبة ثم اللوحة داخلها
    t = time.time()
    plates, vehicles = P.find_plates(bgr, return_vehicles=True)
    times[1] = time.time() - t
    det = bgr.copy()
    for v in vehicles:
        P.draw_box(det, v, f"vehicle {v[4]:.0%}", (0, 140, 255))   # BGR: برتقالي
    for p in plates:
        P.draw_box(det, p, f"plate {p[4]:.0%}", (0, 255, 0))
    o["det"] = rgb(det)
    if not plates:
        o["res"] = result_html([], time.time() - t_all)
        yield out(2, None)
        return
    yield out(2, 2)

    # 3) قص أوضح لوحة
    t = time.time()
    best = max(plates, key=lambda p: p[4])
    x1, y1, x2, y2, _ = best
    crop = bgr[y1:y2, x1:x2]
    o["crop"] = rgb(crop_vis(crop))
    times[2] = time.time() - t
    yield out(3, 3)

    # 4) مدخل النموذج: النصف السفلي، رمادي، 64×256
    t = time.time()
    text, conf, inp, logp = read_plate(crop)
    times[3] = time.time() - t
    o["inp"] = cv2.cvtColor(cv2.resize(inp, (768, 192), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB)
    yield out(4, 4)

    # 5) كيف قرأ النموذج
    t = time.time()
    o["ctc"] = ctc_vis(inp, logp)
    times[4] = time.time() - t
    yield out(5, 5)

    # 6) النتيجة: كل اللوحات في الصورة
    t = time.time()
    final, read = bgr.copy(), []
    for p in plates:
        tx, c, _, _ = (text, conf, None, None) if p is best else read_plate(bgr[p[1]:p[3], p[0]:p[2]])
        read.append((tx, c, p[4]))
        P.draw_box(final, p, tx or "?")
    o["final"] = rgb(final)
    times[5] = time.time() - t
    o["res"] = result_html(read, time.time() - t_all)
    yield out(6, None)


HEADER = """
# 🚗 نظام التعرف على لوحات المركبات اليمنية
ارفع صورة مركبة واضغط **اقرأ اللوحة**، وتابع مراحل القراءة من دخول الصورة إلى ظهور الرقم.
"""
CTC_NOTE = """
**كيف يقرأ النموذج:** يقسم الشريط إلى 32 عموداً، وكل عمود يُخرج رقماً أو فراغاً ( _ ).
الأعمدة **الخضراء** حرف جديد، و**البرتقالية** تكرار لنفس الحرف فيُدمج، ثم تُحذف الفراغات فيتكوّن النص.
الأعمدة الزرقاء أسفل الشريط تمثّل ثقة النموذج في كل عمود.
"""

examples = sorted(glob.glob("test_cars/*"))
with gr.Blocks(title="قراءة اللوحات اليمنية") as demo:
    gr.Markdown(HEADER, rtl=True)
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="numpy", label="صورة المركبة", height=380)
            btn = gr.Button("اقرأ اللوحة", variant="primary", size="lg")
            if examples:
                gr.Examples([[e] for e in examples], inp, label="أمثلة")
            status = gr.HTML(status_html(0))
        with gr.Column(scale=2):
            res = gr.HTML()
            final = gr.Image(label="⑥ النتيجة النهائية", height=480)
    gr.Markdown("## مراحل القراءة", rtl=True)
    with gr.Row():
        o1 = gr.Image(label="① الصورة الأصلية", height=360)
        o2 = gr.Image(label="② كشف المركبة (برتقالي) ثم اللوحة داخلها (أخضر)", height=360)
    with gr.Row():
        o3 = gr.Image(label="③ اللوحة بعد القص — الإطار الأحمر: الجزء الذي يقرؤه النموذج", height=260)
        o4 = gr.Image(label="④ مدخل النموذج: رمادي 64×256 بكسل", height=260)
    o5 = gr.Image(label="⑤ كيف قرأ النموذج الأرقام عموداً عموداً (CTC)")
    gr.Markdown(CTC_NOTE, rtl=True)
    btn.click(process, inp, [status, o1, o2, o3, o4, o5, final, res])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
