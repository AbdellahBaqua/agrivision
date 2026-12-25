"""Entraînement : python src/train.py --epochs 60"""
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
    a.add_argument("--epochs", type=int, default=60)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--lr", type=float, default=3e-3)
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    torch.manual_seed(a.seed)

    s = splits()
    dl = DataLoader(CropWeedPatches(s["train"]), batch_size=a.batch, shuffle=True, drop_last=True)
    val = [(load_image(i), load_label(i)) for i in s["val"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet().to(device, memory_format=torch.channels_last)  # plus rapide sur CPU
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
    weights = torch.tensor([0.3, 1.5, 1.0], device=device)  # le sol domine, la culture est rare

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    log, best, t0 = [], 0.0, time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for x, y in dl:
            x, y = x.to(device, memory_format=torch.channels_last), y.to(device)
            z = model(x)
            loss = F.cross_entropy(z, y, weight=weights) + dice_loss(z, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        if ep % 5 == 0 or ep == a.epochs:
            model.eval().cpu()
            v = iou(sum(confusion(y, predict(model, im)) for im, y in val))
            model.to(device)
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
