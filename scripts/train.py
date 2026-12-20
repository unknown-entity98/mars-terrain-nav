"""Train FCN-ResNet50 on AI4Mars MSL navcam data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import list_pairs
from src.dataset import MarsDataset
from src.model import build_model, forward

# --- config ---
DATA_ROOT  = "data/ai4mars-dataset-merged-0.6"
EPOCHS     = 5
BATCH_SIZE = 4
LR         = 1e-4
NUM_WORKERS = 2
DEVICE     = "cuda"
CKPT_DIR   = Path("checkpoints")
CKPT_DIR.mkdir(exist_ok=True)

# class weights: median-frequency balancing
# pixel fractions from scan: soil=0.381, bedrock=0.488, sand=0.122, big_rock=0.009
_freqs  = torch.tensor([0.381, 0.488, 0.122, 0.009])
_median = _freqs.median()
CLASS_WEIGHTS = (_median / _freqs).to(DEVICE)


def iou_per_class(logits: torch.Tensor, masks: torch.Tensor, num_classes=4, ignore=255):
    preds = logits.argmax(dim=1)
    ious = []
    for c in range(num_classes):
        valid   = masks != ignore
        pred_c  = (preds == c) & valid
        label_c = (masks == c) & valid
        inter   = (pred_c & label_c).sum().item()
        union   = (pred_c | label_c).sum().item()
        ious.append(inter / union if union > 0 else float("nan"))
    return ious


def evaluate(model, loader):
    model.eval()
    all_logits, all_masks = [], []
    with torch.no_grad():
        for imgs, masks in loader:
            imgs  = imgs.to(DEVICE)
            masks = masks.to(DEVICE)
            all_logits.append(forward(model, imgs).cpu())
            all_masks.append(masks.cpu())
    logits = torch.cat(all_logits)
    masks  = torch.cat(all_masks)
    return iou_per_class(logits, masks)


def main():
    print("Loading datasets...")
    train_pairs = list_pairs(DATA_ROOT, "train")
    test_pairs  = list_pairs(DATA_ROOT, "min2")

    train_ds = MarsDataset(train_pairs)
    test_ds  = MarsDataset(test_pairs)
    print(f"  train: {len(train_ds)}  test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    model     = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS, ignore_index=255)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    class_names = ["soil", "bedrock", "sand", "big rock"]

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, n_batches = 0.0, 0

        for batch_idx, (imgs, masks) in enumerate(train_loader):
            imgs  = imgs.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = forward(model, imgs)
            loss   = criterion(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

            if batch_idx % 100 == 0:
                print(f"  epoch {epoch} | batch {batch_idx}/{len(train_loader)} "
                      f"| loss {loss.item():.4f}")

        avg_loss = total_loss / n_batches
        ious = evaluate(model, test_loader)
        mean_iou = sum(v for v in ious if v == v) / sum(1 for v in ious if v == v)

        print(f"\nepoch {epoch} | avg loss {avg_loss:.4f} | mean IoU {mean_iou:.3f}")
        for name, iou in zip(class_names, ious):
            print(f"  {name:>10}: {iou:.3f}" if iou == iou else f"  {name:>10}: n/a")

        ckpt = CKPT_DIR / f"epoch{epoch:02d}_miou{mean_iou:.3f}.pt"
        torch.save(model.state_dict(), ckpt)
        print(f"  saved {ckpt}\n")


if __name__ == "__main__":
    main()
