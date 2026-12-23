"""Train a YOLO segmentation model to find big rocks (run make_yolo_rocks.py first).

    python scripts/train_yolo_rocks.py                          # yolo11n-seg, pretrained, 1024 px
    python scripts/train_yolo_rocks.py --weights yolo11s-seg.pt --epochs 100

Note on licence: Ultralytics code and the models it trains are AGPL-3.0 (per Ultralytics'
own licence page). Fine for this public repo; it matters if someone wants to ship the
model inside a closed product.
"""
import argparse
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="yolo_rocks/data.yaml")
    ap.add_argument("--weights", default="yolo11n-seg.pt",
                    help="pretrained checkpoint, or a .yaml (e.g. yolo11n-seg.yaml) to start from scratch")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1024, help="Navcam frames are 1024 px; smaller is faster, rocks get smaller")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="e.g. 0, cpu, mps; default lets Ultralytics choose")
    ap.add_argument("--name", default="big_rock")
    args = ap.parse_args(argv)

    from ultralytics import YOLO  # imported here so the rest of the repo doesn't need it

    model = YOLO(args.weights)
    model.train(data=str(Path(args.data).resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, project=str(Path("runs/yolo_rocks").resolve()), name=args.name,
                fliplr=0.5, flipud=0.0,  # left-right only: the sky is always at the top
                plots=False)
    print(f"best weights: runs/yolo_rocks/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
