"""Plot 5 image/mask pairs to sanity-check the data loader."""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data import DATA_ROOT, list_pairs, load_pair, CLASSES, UNLABELED

# one distinct colour per class
COLOURS = {
    0: (0.76, 0.60, 0.42),  # soil      – sandy brown
    1: (0.45, 0.45, 0.45),  # bedrock   – grey
    2: (0.93, 0.85, 0.57),  # sand      – pale yellow
    3: (0.72, 0.25, 0.25),  # big rock  – dark red
}


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.float32)
    for class_id, colour in COLOURS.items():
        rgb[mask == class_id] = colour
    return rgb


def has_two_classes(pair) -> bool:
    """Skip blank or single-class masks: they show nothing about the task."""
    present = set(np.unique(load_pair(*pair)[1])) - {UNLABELED}
    return len(present) >= 2


pairs = []
for pair in list_pairs(DATA_ROOT):
    if has_two_classes(pair):
        pairs.append(pair)
    if len(pairs) == 5:
        break

fig, axes = plt.subplots(5, 2, figsize=(10, 20))

for i in range(5):
    img, mask = load_pair(*pairs[i])
    axes[i, 0].imshow(img, cmap="gray")
    axes[i, 0].set_title(Path(pairs[i][0]).name, fontsize=7)
    axes[i, 0].axis("off")

    axes[i, 1].imshow(mask_to_rgb(mask))
    axes[i, 1].set_title("mask", fontsize=7)
    axes[i, 1].axis("off")

legend = [mpatches.Patch(color=COLOURS[k], label=v) for k, v in CLASSES.items()]
legend.append(mpatches.Patch(color=(0, 0, 0), label="unlabelled"))
fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=9)
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig("scripts/sample_pairs.png", dpi=120)
print("saved scripts/sample_pairs.png")
