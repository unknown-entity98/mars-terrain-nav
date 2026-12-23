"""Train FCN-ResNet50 on AI4Mars MSL Navcam data.

The epoch is chosen on a validation split held out from the training labels.
The gold test sets are scored once, with the chosen checkpoint, at the end.
"""
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import CLASSES, DATA_ROOT, UNLABELED, list_pairs
from src.dataset import MarsDataset
from src.metrics import confusion, iou_per_class, mean_iou, precision_recall
from src.model import NUM_CLASSES, build_model, forward

# --- config ---
EPOCHS      = 5
BATCH_SIZE  = 4
LR          = 1e-4
NUM_WORKERS = 2
VAL_FRACTION = 0.1   # last 10% of the time-sorted training labels
SEED        = 0
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR    = Path("checkpoints")
RESULTS     = Path("results/segmentation_baseline.json")

# class weights: median-frequency balancing
# pixel fractions from a scan of the training masks: soil, bedrock, sand, big rock
_freqs = torch.tensor([0.381, 0.488, 0.122, 0.009])
CLASS_WEIGHTS = _freqs.median() / _freqs


def split_train_val(pairs, val_fraction):
    """Hold out the last block of filename-sorted pairs.

    Navcam filenames start with the spacecraft clock, so sorting by name keeps
    neighbouring (near-duplicate) frames together. A random split would put
    near-identical frames on both sides and inflate the validation score.
    """
    pairs = sorted(pairs, key=lambda p: p[1].name)
    n_val = max(1, int(len(pairs) * val_fraction))
    return pairs[:-n_val], pairs[-n_val:]


def evaluate(model, loader) -> np.ndarray:
    """Return the confusion matrix over the whole loader."""
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for imgs, masks in loader:
            preds = forward(model, imgs.to(DEVICE)).argmax(dim=1).cpu().numpy()
            cm += confusion(preds, masks.numpy(), NUM_CLASSES, ignore=UNLABELED)
    return cm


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


def loader(pairs, shuffle):
    return DataLoader(MarsDataset(pairs), batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=NUM_WORKERS, pin_memory=DEVICE == "cuda")


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    CKPT_DIR.mkdir(exist_ok=True)

    train_pairs, val_pairs = split_train_val(list_pairs(DATA_ROOT, "train"), VAL_FRACTION)
    train_loader, val_loader = loader(train_pairs, True), loader(val_pairs, False)
    print(f"train: {len(train_loader.dataset)}  val: {len(val_loader.dataset)}")

    model = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(DEVICE), ignore_index=UNLABELED)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history, best_miou, best_ckpt = [], -1.0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch_idx, (imgs, masks) in enumerate(train_loader):
            logits = forward(model, imgs.to(DEVICE))
            loss = criterion(logits, masks.to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if batch_idx % 100 == 0:
                print(f"  epoch {epoch} | batch {batch_idx}/{len(train_loader)} | loss {loss.item():.4f}")

        avg_loss = total_loss / len(train_loader)
        val = report(f"epoch {epoch} | avg loss {avg_loss:.4f} | val", evaluate(model, val_loader))
        history.append({"epoch": epoch, "avg_loss": avg_loss, "val_miou": val["miou"]})

        ckpt = CKPT_DIR / f"epoch{epoch:02d}.pt"
        torch.save(model.state_dict(), ckpt)
        if val["miou"] > best_miou:
            best_miou, best_ckpt = val["miou"], ckpt

    # Test sets are touched once, with the checkpoint chosen on validation.
    print(f"\nbest on val: {best_ckpt} (val mIoU {best_miou:.3f})")
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
    test = {s: report(f"test {s}", evaluate(model, loader(list_pairs(DATA_ROOT, s), False)))
            for s in ("min1", "min2", "min3")}

    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({
        "chosen_checkpoint": str(best_ckpt), "val_miou": best_miou,
        "history": history, "test": test,
        "config": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
                   "val_fraction": VAL_FRACTION, "seed": SEED, "image_size": 512},
    }, indent=2))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
