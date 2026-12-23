"""Score the terrain model alone and with YOLO's big rocks merged in, on a gold test set.

    python scripts/eval_fused.py checkpoints/baseline/epoch03.pt runs/yolo_rocks/big_rock/weights/best.pt
    python scripts/eval_fused.py checkpoints/mobilenet/epoch12.pt <yolo best.pt> --model deeplabv3_mobilenet --mode crop

Three versions are scored, each with per-class IoU, precision, recall and a confusion matrix:
  terrain only: the terrain model on its own
  yolo rocks:   big rock only where YOLO finds it; elsewhere the terrain model's next-best class
  union rocks:  big rock wherever either model says so
All are scored at native label resolution, the same way as train.py and benchmark.py.
Writes results/<name>_<split>.json and results/<name>_<split>_confusion.png.
"""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn.functional as F

from src.data import CLASSES, DATA_ROOT, UNLABELED, list_pairs, load_pair
from src.dataset import SIZE
from src.metrics import confusion, iou_per_class, mean_iou, pixel_accuracy, precision_recall
from src.model import MODELS, NUM_CLASSES, forward, load_checkpoint
from src.rocks import BIG_ROCK, fuse

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def terrain_logits(model, img: np.ndarray, mode: str) -> np.ndarray:
    x = torch.from_numpy(img.astype(np.float32) / 255.0)[None, None].to(DEVICE)
    with torch.no_grad():
        if mode == "resize":
            small = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
            out = F.interpolate(forward(model, small), size=x.shape[-2:], mode="bilinear", align_corners=False)
        else:
            out = forward(model, x)
    return out[0].cpu().numpy()


def yolo_rock_mask(yolo, img_path, shape, conf, imgsz) -> np.ndarray:
    res = yolo.predict(source=str(img_path), conf=conf, imgsz=imgsz, retina_masks=True, verbose=False)[0]
    if res.masks is None:
        return np.zeros(shape, dtype=bool)
    masks = res.masks.data.cpu().numpy() > 0.5
    rock = masks.any(0)
    if rock.shape != shape:  # retina masks are at the original size; guard anyway
        rock = np.array(torch.nn.functional.interpolate(
            torch.from_numpy(rock[None, None].astype(np.float32)), size=shape)[0, 0] > 0.5)
    return rock


def report(name, cm, ms=None):
    """Print per-class IoU, precision and recall, then the confusion matrix; return them as a dict."""
    ious, (prec, rec) = iou_per_class(cm), precision_recall(cm)
    timing = f"   (YOLO {ms:.1f} ms/image)" if ms is not None else ""
    print(f"\n== {name} ==   mIoU {mean_iou(cm):.3f}   pixel accuracy {pixel_accuracy(cm):.3f}{timing}")
    print(f"  {'class':>10}    IoU   prec  recall   labelled px")
    for c, label in CLASSES.items():
        print(f"  {label:>10}  {ious[c]:.3f}  {prec[c]:5.3f}  {rec[c]:6.3f}   {cm[c].sum():>12,}")
    names = [CLASSES[c] for c in CLASSES]
    print("  confusion, % of each true class (rows = true, cols = predicted):")
    print("  " + " " * 12 + "".join(f"{n:>10}" for n in names))
    row_pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    for c, label in CLASSES.items():
        print(f"  {label:>10}  " + "".join(f"{v:>9.1f}%" for v in row_pct[c]))
    return {"miou": mean_iou(cm), "pixel_accuracy": pixel_accuracy(cm),
            "iou": {CLASSES[c]: float(ious[c]) for c in CLASSES},
            "precision": {CLASSES[c]: float(prec[c]) for c in CLASSES},
            "recall": {CLASSES[c]: float(rec[c]) for c in CLASSES},
            "confusion": cm.tolist(),  # pixel counts, rows = true class, cols = predicted
            "yolo_ms_per_image": ms}


def summary(results):
    print(f"\n{'':>14}  {'mIoU':>6}  {'big rock IoU':>12}  {'prec':>6}  {'recall':>6}")
    for name, r in results.items():
        print(f"{name:>14}  {r['miou']:.3f}  {r['iou']['big rock']:>12.3f}  "
              f"{r['precision']['big rock']:6.3f}  {r['recall']['big rock']:6.3f}")


def save_confusion_figure(results, path):
    """One row-normalised confusion matrix per variant, side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [CLASSES[c] for c in CLASSES]
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4))
    for ax, (title, r) in zip(np.atleast_1d(axes), results.items()):
        cm = np.array(r["confusion"], dtype=float)
        pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center",
                        color="white" if pct[i, j] > 50 else "black", fontsize=9)
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_title(f"{title}\nmIoU {r['miou']:.3f}", fontsize=10)
        ax.set_xlabel("predicted")
    np.atleast_1d(axes)[0].set_ylabel("true")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("terrain_checkpoint")
    ap.add_argument("yolo_weights")
    ap.add_argument("--model", default="fcn_resnet50", choices=list(MODELS))
    ap.add_argument("--mode", default="resize", choices=["resize", "crop"], help="how the terrain model was trained")
    ap.add_argument("--split", default="min2", choices=["min1", "min2", "min3"])
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--name", default="fused")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    terrain = load_checkpoint(args.terrain_checkpoint, args.model, device=DEVICE)
    yolo = YOLO(args.yolo_weights)
    pairs = list_pairs(DATA_ROOT, args.split)[: args.limit]

    cms = {k: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for k in ("terrain only", "yolo rocks", "union rocks")}
    yolo_times = []
    for img_path, lbl_path in pairs:
        img, mask = load_pair(img_path, lbl_path)
        if not (mask != UNLABELED).any():
            continue
        logits = terrain_logits(terrain, img, args.mode)
        t0 = time.perf_counter()
        rock = yolo_rock_mask(yolo, img_path, mask.shape, args.conf, args.imgsz)
        yolo_times.append(time.perf_counter() - t0)
        cms["terrain only"] += confusion(logits.argmax(0), mask, NUM_CLASSES, ignore=UNLABELED)
        cms["yolo rocks"] += confusion(fuse(logits, rock, "yolo"), mask, NUM_CLASSES, ignore=UNLABELED)
        cms["union rocks"] += confusion(fuse(logits, rock, "union"), mask, NUM_CLASSES, ignore=UNLABELED)

    ms = 1000 * float(np.median(yolo_times[3:] or yolo_times))
    print(f"{args.split}: {len(yolo_times)} images, YOLO conf {args.conf}")
    results = {name: report(name, cm, None if name == "terrain only" else ms) for name, cm in cms.items()}
    summary(results)
    out = Path("results") / f"{args.name}_{args.split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "images": len(yolo_times), "results": results}, indent=2))
    fig = Path("results") / f"{args.name}_{args.split}_confusion.png"
    save_confusion_figure(results, fig)
    print(f"\nwrote {out} and {fig}")


if __name__ == "__main__":
    main()
