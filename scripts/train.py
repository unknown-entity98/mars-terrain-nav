"""Train a terrain segmentation model on AI4Mars MSL Navcam data.

The epoch is chosen on a validation split held out from the training labels.
The gold test sets are scored once, with the chosen checkpoint, at the end.
All scores are computed at native label resolution, so runs are comparable.

Defaults reproduce the clean baseline. Turn on one change at a time:

    python scripts/train.py --name baseline
    python scripts/train.py --name crops     --mode crop --augment
    python scripts/train.py --name longer    --mode crop --augment --epochs 20 --cosine
    python scripts/train.py --name oversample --mode crop --augment --epochs 20 --cosine --oversample-rock
    python scripts/train.py --name softer    --mode crop --augment --epochs 20 --cosine --weights sqrt --dice
    python scripts/train.py --name mobilenet --mode crop --augment --epochs 20 --cosine --model deeplabv3_mobilenet

Distillation: a trained big model teaches the small one. Train the teacher in the same --mode first.

    python scripts/train.py --name distilled --mode crop --augment --epochs 20 --cosine \
        --model deeplabv3_mobilenet --teacher checkpoints/crops/epoch05.pt --teacher-model fcn_resnet50
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data import CLASSES, DATA_ROOT, UNLABELED, list_pairs
from src.dataset import SIZE, MarsDataset
from src.index import class_index
from src.losses import dice_loss, distill_loss
from src.metrics import confusion, iou_per_class, mean_iou, precision_recall
from src.model import MODELS, NUM_CLASSES, build_model, count_parameters, forward, load_checkpoint

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
BIG_ROCK = 3

# Pixel fractions from a scan of the training masks: soil, bedrock, sand, big rock.
PIXEL_FRACTIONS = torch.tensor([0.381, 0.488, 0.122, 0.009])


def class_weights(kind: str) -> torch.Tensor | None:
    """median: median frequency / frequency (big rock ~13.6, about 42x soil).
    sqrt: square root of that (big rock ~3.7), a softer push toward rare classes."""
    if kind == "none":
        return None
    w = PIXEL_FRACTIONS.median() / PIXEL_FRACTIONS
    return w.sqrt() if kind == "sqrt" else w


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="baseline", help="results/<name>.json and checkpoints/<name>/")
    ap.add_argument("--model", default="fcn_resnet50", choices=list(MODELS))
    ap.add_argument("--mode", default="resize", choices=["resize", "crop"],
                    help="resize: whole image shrunk to 512; crop: random 512 crops at native resolution")
    ap.add_argument("--augment", action="store_true", help="left-right flips and small brightness changes")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--cosine", action="store_true", help="cosine learning-rate decay over all steps")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--weights", default="median", choices=["median", "sqrt", "none"])
    ap.add_argument("--dice", action="store_true", help="add a Dice loss term to cross-entropy")
    ap.add_argument("--oversample-rock", action="store_true",
                    help="draw images containing big rock more often, and centre half their crops on it")
    ap.add_argument("--rock-share", type=float, default=0.25,
                    help="with --oversample-rock: target share of samples that contain big rock")
    ap.add_argument("--teacher", default=None, help="checkpoint of a trained model to distil from")
    ap.add_argument("--teacher-model", default="fcn_resnet50", choices=list(MODELS))
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="with --teacher: weight of the distillation term; 1 - alpha goes to the labels")
    ap.add_argument("--temperature", type=float, default=2.0,
                    help="with --teacher: softens both models' class probabilities before comparing them")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def split_train_val(pairs, val_fraction):
    """Hold out the last block of filename-sorted pairs.

    Navcam filenames start with the spacecraft clock, so sorting by name keeps
    neighbouring (near-duplicate) frames together. A random split would put
    near-identical frames on both sides and inflate the validation score.
    """
    pairs = sorted(pairs, key=lambda p: p[1].name)
    n_val = max(1, int(len(pairs) * val_fraction))
    return pairs[:-n_val], pairs[-n_val:]


def rock_sampler(dataset: MarsDataset, rock_share: float) -> WeightedRandomSampler:
    """Weights so that about rock_share of drawn samples contain big rock."""
    has = np.array(dataset.has_rock)
    n_rock, n_other = has.sum(), (~has).sum()
    if n_rock == 0 or n_other == 0:
        raise ValueError("oversampling needs images both with and without big rock")
    w = np.where(has, rock_share / n_rock, (1 - rock_share) / n_other)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(dataset), replacement=True)


def predict_native(model, imgs, mode):
    """Logits at the input's native size. Models trained on resized images see a 512 input."""
    if mode == "resize":
        small = F.interpolate(imgs, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        return F.interpolate(forward(model, small), size=imgs.shape[-2:], mode="bilinear", align_corners=False)
    return forward(model, imgs)


def evaluate(model, loader, mode):
    """Return (confusion matrix, mean milliseconds per image) over the whole loader."""
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    elapsed, n = 0.0, 0
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(DEVICE)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = predict_native(model, imgs, mode)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - t0
            n += imgs.shape[0]
            cm += confusion(logits.argmax(1).cpu().numpy(), masks.numpy(), NUM_CLASSES, ignore=UNLABELED)
    return cm, 1000 * elapsed / max(n, 1)


def report(name, cm):
    ious = iou_per_class(cm)
    precision, recall = precision_recall(cm)
    print(f"{name}: mIoU {mean_iou(cm):.3f}")
    print(f"  {'class':>10}   IoU    prec   recall   labelled px")
    for c, label in CLASSES.items():
        print(f"  {label:>10}: {ious[c]:.3f}  {precision[c]:.3f}  {recall[c]:.3f}   {cm[c].sum():,}")
    return {"miou": mean_iou(cm),
            "iou": {CLASSES[c]: float(ious[c]) for c in CLASSES},
            "precision": {CLASSES[c]: float(precision[c]) for c in CLASSES},
            "recall": {CLASSES[c]: float(recall[c]) for c in CLASSES},
            "labelled_pixels": {CLASSES[c]: int(cm[c].sum()) for c in CLASSES},
            "confusion": cm.tolist()}  # rows = true class, cols = predicted


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    ckpt_dir = CKPT_DIR / args.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_train = list_pairs(DATA_ROOT, "train")
    index = class_index(all_train, "train")
    train_pairs, val_pairs = split_train_val(all_train, args.val_fraction)

    train_ds = MarsDataset(train_pairs, mode=args.mode, augment=args.augment, index=index,
                           rock_crop_prob=0.5 if args.oversample_rock else 0.0)
    val_ds = MarsDataset(val_pairs, mode="full", index=index)
    sampler = rock_sampler(train_ds, args.rock_share) if args.oversample_rock else None
    pin = DEVICE == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=args.workers, pin_memory=pin,
                              drop_last=True)  # a batch of 1 breaks DeepLab's batch norm
    # batch 1 at native resolution: safe even if image sizes differ
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=args.workers, pin_memory=pin)
    print(f"train: {len(train_ds)} ({sum(train_ds.has_rock)} with big rock)  val: {len(val_ds)}")

    model = build_model(args.model).to(DEVICE)
    weights = class_weights(args.weights)
    criterion = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(DEVICE),
                                    ignore_index=UNLABELED)
    teacher = None
    if args.teacher:
        teacher = load_checkpoint(args.teacher, args.teacher_model, device=DEVICE)  # eval mode, frozen
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"distilling from {args.teacher} ({args.teacher_model}, {count_parameters(teacher) / 1e6:.1f}M), "
              f"alpha {args.alpha}, temperature {args.temperature}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
                 if args.cosine else None)

    history, best_miou, best_ckpt = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_idx, (imgs, masks) in enumerate(train_loader):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            logits = forward(model, imgs)
            loss = criterion(logits, masks)
            if args.dice:
                loss = loss + dice_loss(logits, masks)
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = forward(teacher, imgs)
                loss = (1 - args.alpha) * loss + args.alpha * distill_loss(logits, teacher_logits, args.temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler:
                scheduler.step()
            total_loss += loss.item()
            if batch_idx % 100 == 0:
                print(f"  epoch {epoch} | batch {batch_idx}/{len(train_loader)} | loss {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        val_cm, _ = evaluate(model, val_loader, args.mode)
        val = report(f"epoch {epoch} | avg loss {avg_loss:.4f} | val", val_cm)
        history.append({"epoch": epoch, "avg_loss": avg_loss, "val_miou": val["miou"],
                        "val_big_rock_iou": val["iou"]["big rock"]})

        ckpt = ckpt_dir / f"epoch{epoch:02d}.pt"
        torch.save(model.state_dict(), ckpt)
        if val["miou"] > best_miou:
            best_miou, best_ckpt = val["miou"], ckpt

    # Test sets are touched once, with the checkpoint chosen on validation.
    print(f"\nbest on val: {best_ckpt} (val mIoU {best_miou:.3f})")
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
    test, ms = {}, {}
    for split in ("min1", "min2", "min3"):
        pairs = list_pairs(DATA_ROOT, split)
        loader = DataLoader(MarsDataset(pairs, mode="full", index=class_index(pairs, split)),
                            batch_size=1, num_workers=args.workers, pin_memory=pin)
        cm, ms[split] = evaluate(model, loader, args.mode)
        test[split] = report(f"test {split}", cm)

    n_params = count_parameters(model)
    print(f"\nparameters: {n_params / 1e6:.1f}M   inference: {ms['min2']:.1f} ms/image on {DEVICE}")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{args.name}.json"
    out.write_text(json.dumps({
        "args": vars(args), "device": DEVICE,
        "parameters": n_params, "ms_per_image_min2": ms["min2"],
        "chosen_checkpoint": str(best_ckpt), "val_miou": best_miou,
        "history": history, "test": test,
    }, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
