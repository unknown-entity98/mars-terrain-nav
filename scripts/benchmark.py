"""Accuracy against cost for one trained checkpoint, on CPU.

For each input size, scores the checkpoint on a gold test set (at native label
resolution, with per-class IoU, precision and recall) and times it on the CPU.
With --onnx it also exports the model to ONNX and scores an fp32 and an 8-bit
(int8, static quantisation calibrated on training images) version the same way.

    # re-score a checkpoint trained with --mode resize (including a run from main)
    python scripts/benchmark.py checkpoints/baseline/epoch03.pt --name baseline
    # a crop-trained MobileNet at two input sizes, plus ONNX fp32 and int8
    python scripts/benchmark.py checkpoints/mobilenet/epoch12.pt --model deeplabv3_mobilenet \
        --sizes 512 256 --onnx --name mobilenet

Input size S means the network sees an S x S copy of each image and its output is
resized back to the label's resolution before scoring, so every row is scored the same way.
Timings are this machine's CPU, single image, after warm-up: a stand-in for a small
onboard computer, not a measurement on one.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn.functional as F

from src.data import CLASSES, DATA_ROOT, UNLABELED, list_pairs
from src.dataset import MarsDataset
from src.index import class_index
from src.metrics import confusion, iou_per_class, mean_iou, precision_recall
from src.model import IMAGENET_MEAN, IMAGENET_STD, MODELS, NUM_CLASSES, count_parameters, load_checkpoint

BIG_ROCK = 3


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--name", default=None, help="results/benchmark_<name>.json (default: checkpoint folder)")
    ap.add_argument("--model", default="fcn_resnet50", choices=list(MODELS))
    ap.add_argument("--sizes", type=int, nargs="+", default=[512], help="network input sizes to try")
    ap.add_argument("--split", default="min2", choices=["min1", "min2", "min3"])
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N test images (faster; the JSON records it)")
    ap.add_argument("--onnx", action="store_true", help="also score ONNX fp32 and int8 versions")
    ap.add_argument("--calib", type=int, default=32, help="training images used to calibrate int8")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for both PyTorch and ONNX Runtime")
    ap.add_argument("--no-normalize", action="store_true", help="for checkpoints from commit c0c453c")
    return ap.parse_args(argv)


def prepare(img: torch.Tensor, size: int, normalize: bool) -> np.ndarray:
    """(1, 1, H, W) in [0, 1] -> (1, 3, size, size) float32, as the network expects."""
    x = F.interpolate(img, size=(size, size), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    if normalize:
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.numpy().astype(np.float32)


def score(run, loader, size, normalize, warmup=3):
    """run: function (1,3,S,S) array -> (1,C,S,S) logits array. Returns (cm, ms per image)."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    times = []
    for i, (img, mask) in enumerate(loader):
        x = prepare(img, size, normalize)
        t0 = time.perf_counter()
        logits = run(x)
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)
        up = F.interpolate(torch.from_numpy(logits), size=mask.shape[-2:], mode="bilinear", align_corners=False)
        cm += confusion(up.argmax(1).numpy(), mask.numpy(), NUM_CLASSES, ignore=UNLABELED)
    if not times:  # very small sets: time everything rather than nothing
        times = [dt]
    return cm, 1000 * float(np.median(times))


def summarise(label, size, cm, ms, n_params, size_mb):
    ious = iou_per_class(cm)
    precision, recall = precision_recall(cm)
    row = {"variant": label, "input": size, "miou": mean_iou(cm), "big_rock_iou": float(ious[BIG_ROCK]),
           "big_rock_precision": float(precision[BIG_ROCK]), "big_rock_recall": float(recall[BIG_ROCK]),
           "ms_per_image": ms, "parameters": n_params, "model_mb": size_mb,
           "iou": {CLASSES[c]: float(ious[c]) for c in CLASSES},
           "precision": {CLASSES[c]: float(precision[c]) for c in CLASSES},
           "recall": {CLASSES[c]: float(recall[c]) for c in CLASSES},
           "confusion": cm.tolist()}
    print(f"{label:>12} {size:>5}  mIoU {row['miou']:.3f}  big rock IoU {row['big_rock_iou']:.3f} "
          f"(P {row['big_rock_precision']:.3f} R {row['big_rock_recall']:.3f})  {ms:7.1f} ms  {size_mb:6.1f} MB")
    return row


def export_onnx(model, size, path: Path):
    dummy = torch.zeros(1, 3, size, size)

    class Out(torch.nn.Module):  # the segmentation models return a dict; ONNX wants a tensor
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)["out"]

    torch.onnx.export(Out(model).eval(), dummy, str(path), input_names=["x"], output_names=["logits"],
                      opset_version=17, dynamo=False)


def quantize_int8(fp32_path: Path, int8_path: Path, calib_arrays: list):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": a} for a in calib_arrays])

        def get_next(self):
            return next(self.it, None)

    quantize_static(str(fp32_path), str(int8_path), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    normalize = not args.no_normalize
    name = args.name or Path(args.checkpoint).parent.name
    model = load_checkpoint(args.checkpoint, args.model)
    n_params = count_parameters(model)
    torch_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    pairs = list_pairs(DATA_ROOT, args.split)
    if args.limit:
        pairs = pairs[:args.limit]
    test_ds = MarsDataset(pairs, mode="full", index=class_index(pairs, args.split))
    loader = torch.utils.data.DataLoader(test_ds, batch_size=1)
    print(f"{args.split}: {len(test_ds)} images  |  {platform.processor() or platform.machine()}, "
          f"{args.threads} threads  |  {n_params / 1e6:.1f}M parameters\n")

    rows = []
    for size in args.sizes:
        def run_torch(x):
            with torch.no_grad():
                return model(torch.from_numpy(x))["out"].numpy()
        rows.append(summarise("pytorch fp32", size, *score(run_torch, loader, size, normalize), n_params, torch_mb))

        if args.onnx:
            import onnxruntime as ort
            out_dir = Path("results/onnx") / name
            out_dir.mkdir(parents=True, exist_ok=True)
            fp32, int8 = out_dir / f"fp32_{size}.onnx", out_dir / f"int8_{size}.onnx"
            export_onnx(model, size, fp32)
            calib_pairs = list_pairs(DATA_ROOT, "train")[:: max(1, len(list_pairs(DATA_ROOT, "train")) // args.calib)][:args.calib]
            calib_ds = MarsDataset(calib_pairs, mode="full", index=class_index(calib_pairs, "calib"))
            calib = [prepare(calib_ds[i][0].unsqueeze(0), size, normalize) for i in range(len(calib_ds))]
            quantize_int8(fp32, int8, calib)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = args.threads
            for label, path in (("onnx fp32", fp32), ("onnx int8", int8)):
                sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
                cm, ms = score(lambda x: sess.run(None, {"x": x})[0], loader, size, normalize)
                rows.append(summarise(label, size, cm, ms, n_params, path.stat().st_size / 1e6))

    out = Path("results") / f"benchmark_{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "checkpoint": args.checkpoint, "model": args.model, "split": args.split,
        "images": len(test_ds), "limited": args.limit is not None,
        "cpu": platform.processor() or platform.machine(), "threads": args.threads, "rows": rows,
    }, indent=2))

    print("\nREADME rows:\n| Model | Variant | Input | mIoU | Big rock IoU | ms/image (CPU) | Size (MB) |")
    print("|-------|---------|-------|------|--------------|----------------|-----------|")
    for r in rows:
        print(f"| {args.model} | {r['variant']} | {r['input']} | {r['miou']:.3f} | {r['big_rock_iou']:.3f} | "
              f"{r['ms_per_image']:.0f} | {r['model_mb']:.1f} |")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
