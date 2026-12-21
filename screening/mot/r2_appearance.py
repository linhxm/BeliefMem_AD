"""v008 R2: does appearance carry identity information exactly where association fails? (no training)
Generic features (DINOv2 CLS token, transformers, CPU) on GT crops; a lower bound of the appearance information
(not a person-ReID model). Events, fixed before running, from GT only (tracker-independent):
  (a) overlap: GT persons A, B with IoU >= 0.3 at frame f, reference frame f - FPS (1 s earlier, both present);
      correct if cos(A_f, A_ref) + cos(B_f, B_ref) > cos(A_f, B_ref) + cos(B_f, A_ref). At most 40 pairs per sequence,
      evenly spaced. Same test with a constant-velocity box prediction from the reference (centre distance) as the
      geometry-only comparison.
  (b) re-entry: person absent >= 30 frames, reappears at f; query = crop at f; gallery = last crop before f of every
      person seen so far in the sequence; rank-1 accuracy (chance = 1 / gallery size).
Images are read from the split archive (zip or tar) without extracting the whole split.
Usage: python r2_appearance.py <val_dir> <archive> <fps> <model id>"""
import sys, os, io, zipfile, tarfile, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

VAL, ARC, FPS, MID = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
torch.set_num_threads(8)
proc = AutoImageProcessor.from_pretrained(MID); net = AutoModel.from_pretrained(MID).eval()

if ARC.endswith(".zip"):
    Z = zipfile.ZipFile(ARC); names = {n.split("val/", 1)[1]: n for n in Z.namelist() if "/img1/" in n}
    read = lambda key: Z.read(names[key])
else:
    T = tarfile.open(ARC); names = {m.name.split("val/", 1)[1]: m for m in T.getmembers() if "/img1/" in m.name and "/._" not in m.name}
    read = lambda key: T.extractfile(names[key]).read()


def iou(a, b):
    lt = np.maximum(a[:2], b[:2]); rb = np.minimum(a[2:], b[2:]); inter = np.prod(np.clip(rb - lt, 0, None))
    ar = lambda x: (x[2] - x[0]) * (x[3] - x[1])
    return inter / (ar(a) + ar(b) - inter + 1e-9)


cache = {}
def img(seq, f):
    k = (seq, f)
    if k not in cache:
        key = next(x for x in (f"{seq}/img1/{f:08d}.jpg", f"{seq}/img1/{f:06d}.jpg") if x in names)
        cache.clear(); cache[k] = Image.open(io.BytesIO(read(key))).convert("RGB")
    return cache[k]


@torch.no_grad()
def emb(crops):
    x = proc(images=crops, return_tensors="pt")
    e = net(**x).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(e, dim=-1).numpy()


def crop(seq, f, box):
    im = img(seq, f); x, y, w, h = box
    return im.crop((max(0, x), max(0, y), min(im.width, x + w), min(im.height, y + h))).resize((224, 224))


ov_app, ov_geo, re_hit, re_n = [], [], [], []
for seq in sorted(os.listdir(VAL)):
    gt = np.loadtxt(f"{VAL}/{seq}/gt/gt.txt", delimiter=",", ndmin=2)
    by_f = {int(f): gt[gt[:, 0] == f] for f in np.unique(gt[:, 0])}
    box = {(int(r[0]), int(r[1])): r[2:6] for r in gt}
    # (a) overlap pairs
    pairs = []
    for f, g in by_f.items():
        if f - FPS not in by_f:
            continue
        tl = np.c_[g[:, 2:4], g[:, 2:4] + g[:, 4:6]]
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = int(g[i, 1]), int(g[j, 1])
                if iou(tl[i], tl[j]) >= 0.3 and (f - FPS, a) in box and (f - FPS, b) in box:
                    pairs.append((f, a, b))
    pairs = [pairs[k] for k in np.linspace(0, len(pairs) - 1, min(40, len(pairs))).astype(int)] if pairs else []
    pairs.sort()
    for f, a, b in pairs:
        fr = f - FPS
        E = emb([crop(seq, f, box[(f, a)]), crop(seq, f, box[(f, b)])] + [crop(seq, fr, box[(fr, a)]), crop(seq, fr, box[(fr, b)])])
        ov_app.append(E[0] @ E[2] + E[1] @ E[3] > E[0] @ E[3] + E[1] @ E[2])
        def cv(p):                                                   # centre at f predicted from fr - 1 .. fr
            c1 = box[(fr, p)][:2] + box[(fr, p)][2:] / 2
            c0 = (box[(fr - 1, p)][:2] + box[(fr - 1, p)][2:] / 2) if (fr - 1, p) in box else c1
            return c1 + (c1 - c0) * FPS
        ctr = lambda p: box[(f, p)][:2] + box[(f, p)][2:] / 2
        d = lambda u, v: np.linalg.norm(u - v)
        ov_geo.append(d(ctr(a), cv(a)) + d(ctr(b), cv(b)) < d(ctr(a), cv(b)) + d(ctr(b), cv(a)))
    # (b) re-entry
    last = {}
    for f in sorted(by_f):
        for r in by_f[f]:
            p = int(r[1])
            if p in last and f - last[p] >= 30:
                gal = [(q, lf) for q, lf in last.items() if lf < f]
                if len(gal) >= 2:
                    E = emb([crop(seq, f, r[2:6])] + [crop(seq, lf, box[(lf, q)]) for q, lf in gal])
                    re_hit.append(gal[int(np.argmax(E[1:] @ E[0]))][0] == p); re_n.append(len(gal))
            last[p] = f
    print(f"{seq}: overlap pairs {len(pairs)}, re-entries so far {len(re_hit)}", flush=True)

print(f"\n== {VAL} | {MID}")
print(f"(a) overlapping pairs {len(ov_app)}: appearance correct {np.mean(ov_app):.3f}, constant-velocity geometry correct"
      f" {np.mean(ov_geo):.3f}, both wrong {np.mean(~np.array(ov_app) & ~np.array(ov_geo)):.3f}")
if re_hit:
    print(f"(b) re-entries {len(re_hit)}: rank-1 {np.mean(re_hit):.3f} (chance {np.mean(1 / np.array(re_n)):.3f}, gallery {np.mean(re_n):.1f})")
