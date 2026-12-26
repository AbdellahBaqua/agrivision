"""Entraînement : python src/train.py --epochs 40"""
import argparse
import csv
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import ROOT, CropWeedPatches, load_image, load_label, splits
from metrics import confusion, iou
from model import UNet, predict


def dice_loss(logits, y):
    p = logits.softmax(1)
    t = F.one_hot(y, 3).permute(0, 3, 1, 2).float()
    inter, tot = (p * t).sum((0, 2, 3)), (p + t).sum((0, 2, 3))
    return 1 - ((2 * inter + 1) / (tot + 1)).mean()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--lr", type=float, default=3e-3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a.add_argument("--verbose", action="store_true", help="affiche la perte pendant chaque epoch")
    a.add_argument("--out", default="results", help="dossier de sortie")
    a = a.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("GPU introuvable : vérifiez nvidia-smi et la version de torch, ou ajoutez --device cpu.")
    device = a.device
    print("Entraînement sur", torch.cuda.get_device_name(0) if device == "cuda" else "CPU", flush=True)
    torch.manual_seed(a.seed)

    s = splits()
    dl = DataLoader(CropWeedPatches(s["train"]), batch_size=a.batch, shuffle=True, drop_last=True,
                    num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=True)
    print({k: len(v) for k, v in s.items()}, flush=True)
    val = [(load_image(i), load_label(i)) for i in s["val"]]
    model = UNet().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
    weights = torch.tensor([0.3, 1.0, 2.0], device=device)  # le sol domine, les adventices sont rares

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    log, best, t0 = [], 0.0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for b, (x, y) in enumerate(dl, 1):
            x, y = x.to(device, memory_format=torch.channels_last), y.to(device)
            z = model(x)
            loss = F.cross_entropy(z, y, weight=weights) + dice_loss(z, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
            if a.verbose and (b % 10 == 0 or b == len(dl)):
                print(f"  ep {ep}/{a.epochs}  lot {b}/{len(dl)}  perte {total / b:.3f}  "
                      f"lr {sched.get_last_lr()[0]:.1e}  {time.time() - t0:.0f}s", flush=True)
        if ep % 2 == 0 or ep == a.epochs:
            model.eval()
            v = iou(sum(confusion(y, predict(model, im)) for im, y in val))
            log.append([ep, total / len(dl), *v, v.mean()])
            star = ""
            if v.mean() > best:
                best, star = v.mean(), " *"
                torch.save(model.state_dict(), out / "unet.pt")
            print(f"ep {ep:3d}  perte {total / len(dl):.3f}  IoU val sol/culture/adventice "
                  f"{v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f}  moyenne {v.mean():.3f}  {time.time() - t0:.0f}s{star}", flush=True)
    with open(out / "historique.csv", "w", newline="") as f:
        csv.writer(f).writerows([["epoch", "perte", "iou_sol", "iou_culture", "iou_adventice", "iou_moyen"], *log])


if __name__ == "__main__":
    main()
