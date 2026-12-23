"""Image | label | prediction for a few test images, saved for the README.

Picks test images that contain at least MIN_CLASSES classes (so the figure shows
more than flat soil), always including one with big rock if any exists.

    python scripts/predict_figure.py checkpoints/baseline/epoch03.pt
    python scripts/predict_figure.py checkpoints/crops/epoch05.pt --mode crop
    python scripts/predict_figure.py checkpoints/mobilenet/epoch12.pt --mode crop --model deeplabv3_mobilenet
    python scripts/predict_figure.py <old checkpoint> --no-normalize   # checkpoints from commit c0c453c
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.data import CLASSES, DATA_ROOT, UNLABELED, list_pairs, load_pair
from src.dataset import SIZE
from src.model import MODELS, forward, load_checkpoint

COLOURS = {0: (0.76, 0.60, 0.42), 1: (0.45, 0.45, 0.45),
           2: (0.93, 0.85, 0.57), 3: (0.72, 0.25, 0.25)}
N_ROWS, MIN_CLASSES, BIG_ROCK = 4, 2, 3


def to_rgb(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.float32)  # unlabelled stays black
    for c, colour in COLOURS.items():
        rgb[mask == c] = colour
    return rgb


def pick(pairs):
    """Return up to N_ROWS pairs with at least MIN_CLASSES classes, one with big rock first."""
    rich, rock = [], None
    for pair in pairs:
        present = set(np.unique(load_pair(*pair)[1])) - {UNLABELED}
        if rock is None and BIG_ROCK in present:
            rock = pair
        elif len(present) >= MIN_CLASSES:
            rich.append(pair)
        if rock is not None and len(rich) >= N_ROWS:
            break
    chosen = ([rock] if rock else []) + rich
    return chosen[:N_ROWS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--split", default="min2")
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--model", default="fcn_resnet50", choices=list(MODELS))
    ap.add_argument("--mode", default="resize", choices=["resize", "crop"],
                    help="how the checkpoint was trained: resize predicts on a 512 copy, crop at native size")
    ap.add_argument("--out", default="docs/predictions.png")
    args = ap.parse_args()

    model = load_checkpoint(args.checkpoint, args.model)
    chosen = pick(list_pairs(DATA_ROOT, args.split))
    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 4 * len(chosen)), squeeze=False)

    for row, (img_path, lbl_path) in enumerate(chosen):
        img, mask = load_pair(img_path, lbl_path)
        net_in = img if args.mode == "crop" else np.array(Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR))
        x = torch.from_numpy(net_in).float().unsqueeze(0).unsqueeze(0) / 255.0
        with torch.no_grad():
            pred = forward(model, x, normalize=not args.no_normalize).argmax(1)[0].numpy()
        # back to the label's resolution; show prediction only where a label exists
        pred = np.array(Image.fromarray(pred.astype(np.uint8)).resize(mask.shape[::-1], Image.NEAREST))
        pred = np.where(mask == UNLABELED, UNLABELED, pred)

        for col, (title, panel) in enumerate([("image", img), ("label", to_rgb(mask)),
                                              ("prediction", to_rgb(pred))]):
            ax = axes[row, col]
            ax.imshow(panel, cmap="gray" if col == 0 else None)
            ax.set_title(title if row == 0 else "", fontsize=10)
            ax.axis("off")
        axes[row, 0].set_ylabel(Path(img_path).name, fontsize=7)

    legend = [mpatches.Patch(color=COLOURS[k], label=v) for k, v in CLASSES.items()]
    legend.append(mpatches.Patch(color=(0, 0, 0), label="unlabelled"))
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=9)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    Path(args.out).parent.mkdir(exist_ok=True)
    plt.savefig(args.out, dpi=110)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
