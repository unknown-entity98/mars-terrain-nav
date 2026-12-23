"""Score the terrain model alone and with YOLO's big rocks merged in, on a gold test set.

    python scripts/eval_fused.py checkpoints/baseline/epoch03.pt runs/yolo_rocks/big_rock/weights/best.pt
    python scripts/eval_fused.py checkpoints/mobilenet/epoch12.pt <yolo best.pt> --model deeplabv3_mobilenet --mode crop

--source yolo: big rock only where YOLO finds it (the terrain model's big-rock pixels fall back to its next-best class)
--source union: big rock wherever either model says so
Both are scored at native label resolution, the same way as train.py and benchmark.py.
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
from src.metrics import confusion, iou_per_class, mean_iou, precision_recall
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


def row(name, cm, ms=None):
    ious, (p, r) = iou_per_class(cm), precision_recall(cm)
    extra = f"  {ms:6.1f} ms/img" if ms is not None else ""
    print(f"{name:>18}  mIoU {mean_iou(cm):.3f}  big rock IoU {ious[BIG_ROCK]:.3f} "
          f"(P {p[BIG_ROCK]:.3f} R {r[BIG_ROCK]:.3f}){extra}")
    return {"miou": mean_iou(cm), "iou": {CLASSES[c]: float(ious[c]) for c in CLASSES},
            "precision": {CLASSES[c]: float(p[c]) for c in CLASSES},
            "recall": {CLASSES[c]: float(r[c]) for c in CLASSES}, "confusion": cm.tolist(),
            "yolo_ms_per_image": ms}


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

    cms = {k: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for k in ("terrain only", "fused: yolo", "fused: union")}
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
        cms["fused: yolo"] += confusion(fuse(logits, rock, "yolo"), mask, NUM_CLASSES, ignore=UNLABELED)
        cms["fused: union"] += confusion(fuse(logits, rock, "union"), mask, NUM_CLASSES, ignore=UNLABELED)

    ms = 1000 * float(np.median(yolo_times[3:] or yolo_times))
    print(f"{args.split}: {len(yolo_times)} images, YOLO conf {args.conf}\n")
    results = {name: row(name, cm, None if name == "terrain only" else ms) for name, cm in cms.items()}
    out = Path("results") / f"{args.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "images": len(yolo_times), "results": results}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
