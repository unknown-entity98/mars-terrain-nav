"""Build a YOLO segmentation dataset of big rocks from AI4Mars.

Uses the same train/validation split as scripts/train.py, so the YOLO model never
trains on the frames the terrain model is validated on. Every image with a big rock
is kept; a matching number of rock-free images is added as negatives (empty label
files), so YOLO also learns what isn't a rock.

    python scripts/make_yolo_rocks.py              # writes yolo_rocks/ and yolo_rocks/data.yaml
    python scripts/make_yolo_rocks.py --negatives 0.5
"""
import argparse
import os
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import DATA_ROOT, list_pairs, load_pair
from src.index import class_index
from src.rocks import BIG_ROCK, has_labelled_pixels, yolo_label_lines

OUT = Path("yolo_rocks")


def split_train_val(pairs, val_fraction):
    # same rule as scripts/train.py: last block of filename-sorted pairs is validation
    pairs = sorted(pairs, key=lambda p: p[1].name)
    n_val = max(1, int(len(pairs) * val_fraction))
    return pairs[:-n_val], pairs[-n_val:]


def write_split(pairs, split, index, negatives, rng):
    img_dir, lbl_dir = OUT / "images" / split, OUT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    rock = [p for p in pairs if BIG_ROCK in index[p[1].name]["pixels"]]
    other = [p for p in pairs if BIG_ROCK not in index[p[1].name]["pixels"] and index[p[1].name]["labelled"] > 0]
    chosen = rock + rng.sample(other, min(len(other), int(len(rock) * negatives)))
    n_objects = 0
    for img_path, lbl_path in chosen:
        _, mask = load_pair(img_path, lbl_path)
        if not has_labelled_pixels(mask):
            continue
        lines = yolo_label_lines(mask)
        n_objects += len(lines)
        link = img_dir / img_path.name
        if not link.exists():
            os.symlink(img_path.resolve(), link)  # no copy: the dataset is 16 GB
        (lbl_dir / f"{img_path.stem}.txt").write_text("\n".join(lines))
    print(f"{split}: {len(rock)} images with big rock, {len(chosen) - len(rock)} without, {n_objects} rock outlines")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--negatives", type=float, default=1.0, help="rock-free images per rock image")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    pairs = list_pairs(DATA_ROOT, "train")
    index = class_index(pairs, "train")
    train, val = split_train_val(pairs, args.val_fraction)
    rng = random.Random(args.seed)
    write_split(train, "train", index, args.negatives, rng)
    write_split(val, "val", index, args.negatives, rng)
    (OUT / "data.yaml").write_text(f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: big_rock\n")
    print(f"wrote {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
