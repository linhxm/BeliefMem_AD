"""v008 P2 screening, step 1: DINOv2-small CLS embedding of every detection with score >= 0.6 (DanceTrack val, DiffMOT
YOLOX-X release). Crops resized to 224 x 112 (h x w, person aspect), ImageNet normalisation, L2-normalised, float16.
Output per sequence: <out>/<seq>.npz with frame (scene-relative), row (row index in that frame's detection file), emb.
Usage: python p2_embed.py <val.zip> <Detections.zip> <out_dir>"""
import sys, os, io, zipfile, numpy as np, torch
from PIL import Image
from transformers import AutoModel

VZIP, DETZ, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(8)
net = AutoModel.from_pretrained("facebook/dinov2-small").eval()
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
V = zipfile.ZipFile(VZIP); D = zipfile.ZipFile(DETZ)
dn = [n for n in D.namelist() if n.startswith("DanceTrack/detections_yolox_x/val/") and n.endswith(".txt")]
for seq in sorted({n.split("/")[3] for n in dn}):
    if os.path.exists(f"{OUT}/{seq}.npz"):
        continue
    files = sorted(n for n in dn if n.split("/")[3] == seq)
    off = int(files[0].split("/")[-1][:-4]) - 1
    F, R, crops, E = [], [], [], []

    @torch.no_grad()
    def flush():
        if crops:
            x = (torch.stack(crops) - MEAN) / STD
            E.append(torch.nn.functional.normalize(net(pixel_values=x).last_hidden_state[:, 0], dim=-1).half().numpy())
            crops.clear()
    for n in files:
        a = np.loadtxt(io.BytesIO(D.read(n)), delimiter=",", ndmin=2)
        if not a.size:
            continue
        f = int(n.split("/")[-1][:-4]) - off
        rows = np.where(a[:, 5] >= 0.6)[0]
        if not len(rows):
            continue
        im = Image.open(io.BytesIO(V.read(f"val/{seq}/img1/{f:08d}.jpg"))).convert("RGB")
        for r in rows:
            x, y, w, h = a[r, 1:5]
            c = im.crop((max(0, x), max(0, y), min(im.width, x + w), min(im.height, y + h))).resize((112, 224))
            crops.append(torch.from_numpy(np.asarray(c, np.float32) / 255).permute(2, 0, 1)); F.append(f); R.append(r)
            if len(crops) == 64:
                flush()
    flush()
    np.savez(f"{OUT}/{seq}.npz", frame=np.array(F), row=np.array(R), emb=np.concatenate(E))
    print(seq, len(F), flush=True)
