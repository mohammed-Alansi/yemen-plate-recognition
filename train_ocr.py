# train_ocr.py  —  CRNN + CTC للوحات اليمنية (صف الأرقام اللاتينية السفلي)
import os, csv, random, argparse, time
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image, ImageOps

# ---------- الإعدادات ----------
CHARSET = "0123456789-"
H, W = 64, 256
BAND_TOP = 0.40  # نقرأ من 40% من ارتفاع اللوحة إلى أسفلها
BLANK = 0
char2idx = {c: i + 1 for i, c in enumerate(CHARSET)}
idx2char = {i: c for c, i in char2idx.items()}
NUM_CLASSES = len(CHARSET) + 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def crop_latin_row(img):
    """يقص صف الأرقام اللاتينية السفلي بإحكام (PIL). يُستخدم لـ EasyOCR فقط:
    ضيّق جداً لـ CRNN لأنه يفوّت الأرقام في اللوحات المائلة أو المقصوصة بخلفية."""
    w, h = img.size
    return img.crop((int(.04 * w), int(.66 * h), int(.95 * w), int(.95 * h)))

def crop_band(img):
    """مدخل CRNN: النصف السفلي من اللوحة (من BAND_TOP إلى الأسفل).
    - اللوحة كاملة تُصغّر الأرقام اللاتينية إلى ~9px فتختفي بعد طبقات ResNet الأولى
    - الشريط الضيق (crop_latin_row) يفوّتها في اللوحات المائلة
    هذا الشريط الواسع يحتويها غالباً ويكبّرها ~2.5×."""
    w, h = img.size
    return img.crop((0, int(BAND_TOP * h), w, h))

# ---------- قراءة العينات ----------
def load_samples(root):
    """يرجع (العينات [(مسار، نص، اتجاه)], التقسيم {مسار: train/valid/test} أو None)
    يدعم صيغتين لـ labels.csv:
      1) filename,text            ← الصور في root/images، والتقسيم عشوائي
      2) split,file,text,orient,status (تصدير Roboflow) ← الصور في root/<split>/
         والتقسيم من ocr_split.csv إن وُجد"""
    csv_path = os.path.join(root, "labels.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError("labels.csv غير موجود. شغّل make_labels.py أولاً")
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    samples, split = [], None
    if rows and "file" in rows[0] and "split" in rows[0]:
        for r in rows:
            if r.get("status", "ok") != "ok":
                continue
            p = os.path.join(root, r["split"], r["file"])
            samples.append((p, r["text"].strip(), r.get("orient") or "N"))
        sp_path = os.path.join(root, "ocr_split.csv")
        if os.path.exists(sp_path):
            with open(sp_path, encoding="utf-8-sig") as f:
                split = {os.path.normpath(os.path.join(root, r["key"])): r["split"]
                         for r in csv.DictReader(f)}
    else:
        img_dir = os.path.join(root, "images")
        samples = [(os.path.join(img_dir, r["filename"]), str(r["text"]).strip(), "N") for r in rows]
    ok = [(p, t, o) for p, t, o in samples
          if t and all(c in char2idx for c in t) and os.path.exists(p)]
    print(f"عينات صالحة: {len(ok)} من {len(rows)}")
    return ok, split

def fix_orient(img, orient):
    """يعيد الصورة لوضعها الطبيعي: H معكوسة أفقياً، V مقلوبة رأسياً، R مدوّرة 180°"""
    if orient == "H": return ImageOps.mirror(img)
    if orient == "V": return ImageOps.flip(img)
    if orient == "R": return img.rotate(180)
    return img

# ---------- Dataset ----------
norm = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5], [0.5])]
train_tf = v2.Compose([
    v2.Resize((H, W)),
    v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=8),
    v2.RandomPerspective(distortion_scale=0.2, p=0.5),
    v2.ColorJitter(brightness=0.3, contrast=0.3),
    *norm])
eval_tf = v2.Compose([v2.Resize((H, W)), *norm])

class PlateDS(Dataset):
    def __init__(self, samples, train):
        self.s, self.tf = samples, (train_tf if train else eval_tf)
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        p, t, o = self.s[i]
        img = self.tf(crop_band(fix_orient(Image.open(p).convert("L"), o)))
        return img, torch.tensor([char2idx[c] for c in t]), t

def collate(batch):
    imgs, labs, txts = zip(*batch)
    lens = torch.tensor([len(l) for l in labs])
    return torch.stack(imgs), torch.cat(labs), lens, list(txts)

# ---------- النموذج ----------

class CRNN(nn.Module):
    """ResNet18 (حتى layer3) + BiLSTM + CTC.
    pretrained=True يحمّل أوزان ImageNet (للتدريب فقط)؛ التدريب من الصفر على
    ~700 لوحة كان يعلق عند loss≈2.0 ولا يتعلم إلا رقم المحافظة."""
    def __init__(self, nc, pretrained=False):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # layer3 ينزل بالارتفاع فقط (2,1) حتى يبقى العرض 32 خطوة زمنية لـ CTC
        r.layer3[0].conv1.stride = (2, 1)
        r.layer3[0].downsample[0].stride = (2, 1)
        self.cnn = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool,
                                 r.layer1, r.layer2, r.layer3)      # 256×(H/16)×(W/8)
        # لا نأخذ متوسط الارتفاع: المتوسط يخلط صف الأرقام العربية بالصف اللاتيني
        # فيضيع موضع كل منهما. نُبقي الصفوف كقنوات منفصلة ثم نُسقطها إلى 256
        self.proj = nn.Sequential(nn.Linear(256 * (H // 16), 256), nn.ReLU(True))
        self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(512, nc)
    def forward(self, x):
        x = x.expand(-1, 3, -1, -1)   # رمادي ← 3 قنوات كما تتوقع ResNet
        f = self.cnn(x)
        b, c, h, w = f.shape
        f = self.proj(f.permute(3, 0, 1, 2).reshape(w, b, c * h))   # (T, B, 256)
        o, _ = self.rnn(f)
        return self.fc(o).log_softmax(2)

def decode(logp):
    best = logp.argmax(2).permute(1, 0).cpu().numpy()
    out = []
    for seq in best:
        s, prev = [], BLANK
        for k in seq:
            if k != prev and k != BLANK: s.append(idx2char[int(k)])
            prev = k
        out.append("".join(s))
    return out

# ---------- المقاييس ----------
def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]

@torch.no_grad()
def evaluate(model, loader, show=0):
    model.eval()
    exact = tot = errs = chars = 0
    wrong = []
    for imgs, _, _, txts in loader:
        preds = decode(model(imgs.to(DEVICE)))
        for p, t in zip(preds, txts):
            exact += (p == t); tot += 1
            errs += edit_distance(p, t); chars += len(t)
            if p != t and len(wrong) < show: wrong.append((t, p))
    if tot == 0:
        return 0.0, 1.0, wrong
    return exact / tot, errs / max(chars, 1), wrong

# ---------- التدريب ----------
def main(a):
    random.seed(42); torch.manual_seed(42)
    samples, split = load_samples(a.data)
    if len(samples) < 30:
        raise SystemExit("العينات قليلة جداً (أقل من 30). صحّح labels.csv أو أضف صوراً.")
    if split:
        # تقسيم جاهز (ocr_split.csv) — مبني بحيث لا يتكرر رقم لوحة بين الأقسام
        sets = tuple([s for s in samples if split.get(os.path.normpath(s[0])) == k]
                     for k in ("train", "valid", "test"))
    else:
        # تقسيم حسب الصورة الأصلية حتى لا تقع لوحات نفس الصورة في train و test معاً
        groups = {}
        for s in samples:
            key = os.path.basename(s[0]).rsplit("_p", 1)[0]
            groups.setdefault(key, []).append(s)
        keys = sorted(groups); random.shuffle(keys)
        n = len(keys); n_tr, n_va = int(.8 * n), max(int(.1 * n), 1)
        pick = lambda ks: [s for k in ks for s in groups[k]]
        sets = (pick(keys[:n_tr]), pick(keys[n_tr:n_tr + n_va]), pick(keys[n_tr + n_va:]))
    va, te = [DataLoader(PlateDS(s, False), a.bs, collate_fn=collate, num_workers=0)
              for s in sets[1:]]
    # لوحات اصطناعية (synth_plates.py): تُضاف للتدريب فقط، عينة جديدة كل epoch.
    # التحقق والاختبار على الصور الحقيقية فقط حتى تعبّر النتيجة عن الأداء الفعلي
    synth = load_samples(a.synth)[0] if a.synth else []
    # 300 لوحة اصطناعية محجوزة للتحقق: هل يتعلم النموذج القراءة أصلاً؟ (مقابل التعميم للحقيقي)
    sva = DataLoader(PlateDS(synth[-300:], False), a.bs, collate_fn=collate) if synth else None
    synth = synth[:-300]
    n_syn = min(a.synth_n, len(synth))
    real_tr = [] if a.synth_only else sets[0]
    def train_loader():
        s = real_tr + (random.sample(synth, n_syn) if n_syn else [])
        return DataLoader(PlateDS(s, not a.no_aug), a.bs, shuffle=True, collate_fn=collate, num_workers=0)
    tr = train_loader()
    print(f"train={len(real_tr)} real (+{n_syn} synth/epoch) val={len(sets[1])} test={len(sets[2])} | device={DEVICE}")

    model = CRNN(NUM_CLASSES, pretrained=True).to(DEVICE)
    if a.init:   # مرحلة ثانية: ابدأ من نموذج مدرَّب على الاصطناعي ثم كيّفه على الحقيقي
        model.load_state_dict(torch.load(a.init, map_location=DEVICE))
        print("بدء من:", a.init)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    # جدول ثابت (لا يعتمد على val): CTC يمر بمرحلة ركود طويلة في البداية،
    # وأي تخفيض لـ lr بناءً على val أثناءها يجمّد النموذج قبل أن يتعلم
    if a.const_lr:   # المرحلة الأولى: lr ثابت حتى لا ينخفض قبل أن يتجاوز ركود CTC
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=len(tr), pct_start=0.15)
    best = (-1.0, -1.0)

    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        if ep > 1 and n_syn:
            tr = train_loader()   # نفس عدد الخطوات، لوحات اصطناعية جديدة
        model.train(); total = 0
        for imgs, labs, lens, _ in tr:
            imgs = imgs.to(DEVICE)
            logp = model(imgs)
            in_lens = torch.full((imgs.size(0),), logp.size(0), dtype=torch.long)
            loss = ctc(logp, labs, in_lens, lens)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); total += loss.item()
        acc, cer, _ = evaluate(model, va)
        lr = opt.param_groups[0]["lr"]
        syn = ""
        if sva is not None:
            sacc, scer, _ = evaluate(model, sva)
            syn = f" | synth exact {sacc:.3f} CER {scer:.3f}"
        print(f"epoch {ep:03d} | loss {total/len(tr):.3f} | val exact {acc:.3f} | val CER {cer:.3f}{syn} | lr {lr:.1e} | {time.time()-t0:.0f}s")
        # المرحلة الأولى (--synth-only): يُحفظ حسب الاصطناعي، فالحقيقي لم يُرَ بعد
        score = (sacc, -scer) if a.synth_only and sva is not None else (acc, -cer)
        if score >= best:
            best = score; torch.save(model.state_dict(), a.weights)

    model.load_state_dict(torch.load(a.weights, map_location=DEVICE))
    acc, cer, wrong = evaluate(model, te, show=10)
    print(f"\n== TEST == exact match: {acc:.3f} | CER: {cer:.3f}")
    print("أمثلة أخطاء (الحقيقي -> المتوقع):", wrong)

@torch.no_grad()
def predict(image_path, weights="best_ocr.pt"):
    model = CRNN(NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(weights, map_location=DEVICE)); model.eval()
    x = eval_tf(crop_band(Image.open(image_path).convert("L"))).unsqueeze(0).to(DEVICE)
    return decode(model(x))[0]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)   # بيانات قليلة: دفعة صغيرة = خطوات تعلم أكثر
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weights", default="best_ocr.pt", help="مسار حفظ أفضل نموذج")
    ap.add_argument("--synth", default="", help="مجلد لوحات اصطناعية (synth_plates.py) يُضاف للتدريب")
    ap.add_argument("--synth-n", type=int, default=2000, help="عدد اللوحات الاصطناعية في كل epoch")
    ap.add_argument("--synth-only", action="store_true", help="تدريب على الاصطناعي فقط (المرحلة الأولى)")
    ap.add_argument("--init", default="", help="أوزان يبدأ منها التدريب (المرحلة الثانية)")
    ap.add_argument("--no-aug", action="store_true", help="بلا تشويه عشوائي (المرحلة الأولى)")
    ap.add_argument("--const-lr", action="store_true", help="lr ثابت بدل OneCycle (المرحلة الأولى)")
    main(ap.parse_args())
