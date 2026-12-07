# train_ocr.py  —  CRNN + CTC للوحات اليمنية (صف الأرقام اللاتينية السفلي)
import os, csv, random, argparse
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from PIL import Image

# ---------- الإعدادات ----------
CHARSET = "0123456789-"
H, W = 32, 192
BLANK = 0
char2idx = {c: i + 1 for i, c in enumerate(CHARSET)}
idx2char = {i: c for c, i in char2idx.items()}
NUM_CLASSES = len(CHARSET) + 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def crop_latin_row(img):
    """يقص صف الأرقام اللاتينية السفلي من صورة اللوحة (PIL)"""
    w, h = img.size
    return img.crop((int(.04 * w), int(.66 * h), int(.95 * w), int(.95 * h)))

# ---------- قراءة العينات ----------
def load_samples(root):
    img_dir = os.path.join(root, "images")
    csv_path = os.path.join(root, "labels.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError("labels.csv غير موجود. شغّل make_labels.py أولاً")
    samples = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            samples.append((os.path.join(img_dir, r["filename"]), str(r["text"]).strip()))
    ok = [(p, t) for p, t in samples
          if t and all(c in char2idx for c in t) and os.path.exists(p)]
    print(f"عينات صالحة: {len(ok)} من {len(samples)}")
    return ok

# ---------- Dataset ----------
norm = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5], [0.5])]
train_tf = v2.Compose([
    v2.Resize((H, W)),
    v2.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=5),
    v2.ColorJitter(brightness=0.3, contrast=0.3),
    *norm])
eval_tf = v2.Compose([v2.Resize((H, W)), *norm])

class PlateDS(Dataset):
    def __init__(self, samples, train):
        self.s, self.tf = samples, (train_tf if train else eval_tf)
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        p, t = self.s[i]
        img = self.tf(crop_latin_row(Image.open(p).convert("L")))
        return img, torch.tensor([char2idx[c] for c in t]), t

def collate(batch):
    imgs, labs, txts = zip(*batch)
    lens = torch.tensor([len(l) for l in labs])
    return torch.stack(imgs), torch.cat(labs), lens, list(txts)

# ---------- النموذج ----------
def block(i, o): return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True)]

class CRNN(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.cnn = nn.Sequential(
            *block(1, 64),   nn.MaxPool2d(2, 2),
            *block(64, 128), nn.MaxPool2d(2, 2),
            *block(128, 256), *block(256, 256), nn.MaxPool2d((2, 1)),
            *block(256, 512), nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, (2, 1)), nn.ReLU(True))
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(512, nc)
    def forward(self, x):
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)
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
    samples = load_samples(a.data)
    if len(samples) < 30:
        raise SystemExit("العينات قليلة جداً (أقل من 30). صحّح labels.csv أو أضف صوراً.")
    # تقسيم حسب الصورة الأصلية حتى لا تقع لوحات نفس الصورة في train و test معاً
    groups = {}
    for p, t in samples:
        key = os.path.basename(p).rsplit("_p", 1)[0]
        groups.setdefault(key, []).append((p, t))
    keys = sorted(groups); random.shuffle(keys)
    n = len(keys); n_tr, n_va = int(.8 * n), max(int(.1 * n), 1)
    pick = lambda ks: [s for k in ks for s in groups[k]]
    sets = (pick(keys[:n_tr]), pick(keys[n_tr:n_tr + n_va]), pick(keys[n_tr + n_va:]))
    tr, va, te = [DataLoader(PlateDS(s, i == 0), a.bs, shuffle=(i == 0),
                             collate_fn=collate, num_workers=0) for i, s in enumerate(sets)]
    print(f"train={len(sets[0])} val={len(sets[1])} test={len(sets[2])} | device={DEVICE}")

    model = CRNN(NUM_CLASSES).to(DEVICE)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    best = -1.0

    for ep in range(1, a.epochs + 1):
        model.train(); total = 0
        for imgs, labs, lens, _ in tr:
            imgs = imgs.to(DEVICE)
            logp = model(imgs)
            in_lens = torch.full((imgs.size(0),), logp.size(0), dtype=torch.long)
            loss = ctc(logp, labs, in_lens, lens)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); total += loss.item()
        acc, cer, _ = evaluate(model, va)
        sched.step(1 - acc)
        print(f"epoch {ep:03d} | loss {total/len(tr):.3f} | val exact {acc:.3f} | val CER {cer:.3f}")
        if acc >= best:
            best = acc; torch.save(model.state_dict(), "best_ocr.pt")

    model.load_state_dict(torch.load("best_ocr.pt", map_location=DEVICE))
    acc, cer, wrong = evaluate(model, te, show=10)
    print(f"\n== TEST == exact match: {acc:.3f} | CER: {cer:.3f}")
    print("أمثلة أخطاء (الحقيقي -> المتوقع):", wrong)

@torch.no_grad()
def predict(image_path, weights="best_ocr.pt"):
    model = CRNN(NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(weights, map_location=DEVICE)); model.eval()
    x = eval_tf(crop_latin_row(Image.open(image_path).convert("L"))).unsqueeze(0).to(DEVICE)
    return decode(model(x))[0]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    main(ap.parse_args())
