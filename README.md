# mars-terrain-nav

**Terrain-aware rover navigation on real Mars imagery, built in public.**

A from-scratch pipeline that takes raw Mars rover camera images, classifies terrain, builds a traversal cost map, and plans a safe path — using the same kind of data NASA's rovers actually produce.

> Every claim here comes with a number or a script you can run.

---

## Pipeline

```
camera image
     │
     ▼
terrain segmentation          ← FCN-ResNet50, trained on AI4Mars
     │
     ▼
traversal cost map            ← class → cost lookup (soil cheap, big rock blocked)
     │
     ▼
A* path planner               ← shortest safe path on the cost grid
     │
     ▼
(planned) ROS 2 node          ← wraps the above for a real or simulated rover
```

---

## Results

### Terrain Segmentation — FCN-ResNet50, 5 epochs on AI4Mars MSL navcam

Evaluated on the **min2 gold test set** (322 images, 100% expert agreement).
Best checkpoint: epoch 3.

| Class | IoU |
|-------|-----|
| soil | 0.948 |
| bedrock | 0.857 |
| sand | 0.926 |
| big rock | 0.037 |
| **mean IoU** | **0.692** |

| Epoch | avg loss | mIoU |
|-------|----------|------|
| 1 | 0.390 | 0.640 |
| 2 | 0.240 | 0.642 |
| 3 | 0.195 | **0.692** |
| 4 | 0.169 | 0.665 |
| 5 | 0.155 | 0.669 |

**What works:** soil, bedrock, and sand all exceed IoU 0.85 by epoch 3. The pretrained ResNet backbone transfers well from ImageNet to grayscale Mars imagery when the single channel is repeated to 3.

**What doesn't (yet):** big rock IoU peaks at 0.052. It makes up only 0.9% of labelled pixels — the model mostly ignores it even with median-frequency class weighting. Next run will try focal loss or sequence-aware oversampling of big-rock frames.

---

## Sample data

Five MSL Navcam images with their crowd-labelled terrain masks (brown = soil, grey = bedrock, yellow = sand, dark red = big rock, black = unlabeled):

![Sample image/mask pairs](scripts/sample_pairs.png)

The sky region is left unlabeled (255) in every mask — labels only cover traversable terrain.

---

## Class distribution (16,064 training masks)

| Class | % of labelled pixels |
|-------|----------------------|
| soil | 38.1% |
| bedrock | 48.8% |
| sand | 12.2% |
| big rock | 0.9% |

Severe imbalance on big rock — addressed with median-frequency class weighting in the loss.

---

## Status

- [x] 1a. Data loader — `list_pairs`, `load_pair`, train + gold test splits
- [x] 1b. Terrain segmentation baseline — FCN-ResNet50, **mIoU 0.692** on min2 test
- [ ] 2. Segmentation → traversal cost map
- [ ] 3. A* planner on the cost map (path cost, failure cases)
- [ ] 4. ROS 2 wrapper + simulation demo
- [ ] 5. Write-up, results chart, demo video

---

## Repo layout

```
src/
  data.py       list_pairs(), load_pair(), CLASSES, UNLABELED
  dataset.py    MarsDataset (PyTorch Dataset, resizes to 512×512)
  model.py      FCN-ResNet50 with 4-class head; forward() handles grayscale input
scripts/
  train.py           training loop — loss, IoU, checkpoints
  visualise_pairs.py plot 5 image/mask pairs
tests/
  test_data.py  loader tests (pairs not empty, shapes match, mask values valid)
devlog/         short daily notes — what ran, the number, what broke
checkpoints/    saved model weights (not committed — large files)
```

---

## Reproducing

```bash
pip install -r requirements.txt

# download AI4Mars from https://zenodo.org/records/15995036
# unpack to data/ai4mars-dataset-merged-0.6/

python scripts/visualise_pairs.py     # sanity check: 5 image/mask pairs
pytest tests/                         # all tests should pass
python scripts/train.py               # train; checkpoints saved per epoch
```

---

## Data

[AI4Mars](https://zenodo.org/records/15995036) (NASA JPL): crowd-labelled Mars rover images for terrain classification. Not committed to this repo (large + separate licence).

**Attribution:** Swan et al., "AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars", CVPR Workshops 2021.

---

## Future directions

- **Big rock recall** — focal loss or sequence-aware oversampling of rare-class frames
- **Cost map** — map {soil, bedrock, sand, big rock} → traversal cost; threshold for impassable
- **A* planner** — run on cost grid, report path cost and failure cases on held-out scenes
- **Uncertainty** — MC-dropout or ensemble to flag low-confidence regions as impassable
- **ROS 2 node** — wrap segmentation + planner into a node that takes a camera topic and publishes a path
- **Simulation** — demo in Gazebo or a lightweight 2D sim with a synthetic cost map

---

## Devlog

Short daily notes in [`devlog/`](devlog/): what I tried, the result (a number), and what broke.

---

## Licence

MIT. See [LICENSE](LICENSE). The AI4Mars dataset has its own terms and is not covered by this licence.
