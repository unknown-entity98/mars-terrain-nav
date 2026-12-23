# mars-terrain-nav

**Terrain-aware rover navigation on real Mars imagery, built in public.**

A from-scratch pipeline for raw Mars rover camera images. Terrain segmentation works today; the traversal cost map and the path planner are the next steps. It uses the same kind of data NASA's rovers actually produce.

> Every claim here comes with a number or a script you can run.

---

## Pipeline

```
camera image
     │
     ▼
terrain segmentation          ← FCN-ResNet50, trained on AI4Mars (done)
     │
     ▼
traversal cost map            ← (next) class → cost lookup (soil cheap, big rock blocked)
     │
     ▼
A* path planner               ← (next) shortest safe path on the cost grid
     │
     ▼
(planned) ROS 2 node          ← wraps the above for a real or simulated rover
```

---

## Results

### Terrain segmentation, first run: FCN-ResNet50, 5 epochs on AI4Mars MSL Navcam

Evaluated on the **min2 gold test set** (expert labels, 100% agreement among at least two labellers), at 512×512.

| Epoch | avg loss | test mIoU |
|-------|----------|-----------|
| 1 | 0.390 | 0.640 |
| 2 | 0.240 | 0.642 |
| 3 | 0.195 | 0.692 |
| 4 | 0.169 | 0.665 |
| 5 | 0.155 | **0.669** |

Per-class IoU at epoch 3:

| Class | IoU |
|-------|-----|
| soil | 0.948 |
| bedrock | 0.857 |
| sand | 0.926 |
| big rock | 0.037 |

**Read this with care.** In this run the test set was scored every epoch, so picking epoch 3 (0.692) would be choosing on the test set. The fair number from this run is the fixed-schedule final epoch, **0.669**. `scripts/train.py` now holds out a validation split, picks the epoch there, and scores the test sets once; the table will be replaced with that run.

**What works:** soil, bedrock and sand are all above 0.85 IoU at epoch 3.

**What doesn't (yet):** big rock is at 0.037. It is only 0.9% of labelled training pixels, and the model mostly ignores it even with median-frequency class weighting. For a rover, that is the class that matters most, so it is the next thing to fix (focal loss, oversampling big-rock frames).

**Known limits of this run:**
- Inputs were not normalised with the ImageNet statistics the pretrained weights expect (fixed in `src/model.py` for the next run).
- Scored on masks resized to 512×512 with nearest-neighbour, not at native resolution, so numbers are not directly comparable with the AI4Mars paper (which reports pixel accuracy, not IoU).
- No floor yet: `scripts/floor_baseline.py` scores "predict bedrock everywhere", the number any model has to beat.

---

## Experiments (next runs)

Each run changes one thing from the one before, is chosen on validation, and is scored once on the gold test sets at native label resolution (so runs compare fairly; the first run above was scored at 512×512). Results land in `results/<name>.json` with per-class IoU, precision, recall, the confusion matrix, parameter count and inference time.

| Run | What changes | Command |
|-----|--------------|---------|
| baseline | clean re-run of the first setup | `python scripts/train.py --name baseline` |
| crops | random 512 crops at full resolution + flips/brightness | `... --name crops --mode crop --augment` |
| longer | 20 epochs, cosine learning-rate decay | `... --name longer --mode crop --augment --epochs 20 --cosine` |
| oversample | draw big-rock images more often | `... --name oversample --mode crop --augment --epochs 20 --cosine --oversample-rock` |
| softer | gentler class weights + Dice loss | `... --name softer --mode crop --augment --epochs 20 --cosine --weights sqrt --dice` |
| mobilenet | 11M-parameter model instead of 33M | `... --name mobilenet --mode crop --augment --epochs 20 --cosine --model deeplabv3_mobilenet` |

Results go here as they come in, including the ones that don't help.

### Accuracy against cost

`scripts/benchmark.py` takes a trained checkpoint and, for each input size, scores it on a gold test set and times it on this machine's CPU, one image at a time. With `--onnx` it also scores an ONNX fp32 export and an 8-bit (int8) version calibrated on training images. It prints ready-to-paste README rows and writes `results/benchmark_<name>.json`.

```bash
python scripts/benchmark.py checkpoints/baseline/epoch03.pt --name baseline --sizes 512 256 --onnx
python scripts/benchmark.py checkpoints/mobilenet/epoch12.pt --model deeplabv3_mobilenet --name mobilenet --sizes 512 256 --onnx
```

CPU timings are a stand-in for a small onboard computer, not a measurement on one.

### Big rocks with YOLO (optional)

Big rocks are rare blobs, so a small instance-segmentation model (YOLO) is tried for them alone and merged into the terrain map.

```bash
python scripts/make_yolo_rocks.py      # big-rock outlines from the same train/val split
python scripts/train_yolo_rocks.py     # yolo11n-seg, 1024 px
python scripts/eval_fused.py checkpoints/baseline/epoch03.pt runs/yolo_rocks/big_rock/weights/best.pt
```

`eval_fused.py` scores the terrain model alone, with big rock taken only from YOLO, and with either model's big rock. For each it prints per-class IoU, precision and recall and the confusion matrix, and saves them to `results/fused_<split>.json` and a side-by-side confusion figure. Ultralytics code and the models it trains are AGPL-3.0 (per Ultralytics' licence page); the rest of this repo is MIT.

---

## Sample data

MSL Navcam images with their crowd-labelled terrain masks (brown = soil, grey = bedrock, yellow = sand, dark red = big rock, black = unlabelled):

![Sample image/mask pairs](scripts/sample_pairs.png)

Sky, the rover's own body and distant terrain are left unlabelled (255); labels cover nearby ground only.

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
- [x] 1b. Terrain segmentation baseline: FCN-ResNet50, **mIoU 0.669** on min2 test (final epoch of the first run)
- [ ] 1c. Re-run with validation-based epoch choice, floor baseline, prediction figure
- [ ] 2. Segmentation → traversal cost map
- [ ] 3. A* planner on the cost map (path cost, failure cases)
- [ ] 4. ROS 2 wrapper + simulation demo
- [ ] 5. Write-up, results chart, demo video

---

## Repo layout

```
src/
  data.py       list_pairs(), load_pair(), CLASSES, UNLABELED, DATA_ROOT
  dataset.py    MarsDataset: resize / random crop / full-resolution modes, flips, brightness
  index.py      cached scan of which classes each mask contains (cache/)
  losses.py     Dice loss
  rocks.py      big-rock outlines for YOLO, and merging YOLO rocks into the terrain map
  metrics.py    confusion matrix, per-class IoU, precision, recall, mean IoU, pixel accuracy
  model.py      FCN-ResNet50 or DeepLabV3-MobileNetV3 with a 4-class head
scripts/
  train.py           training with experiment flags (see Experiments); val picks the epoch, test scored once
  floor_baseline.py  "predict bedrock everywhere" floor on the gold test sets
  predict_figure.py  image | label | prediction figure from a checkpoint
  benchmark.py       accuracy, size and CPU speed of a checkpoint, incl. ONNX int8
  make_yolo_rocks.py / train_yolo_rocks.py / eval_fused.py   YOLO big-rock model and fusion
  visualise_pairs.py plot 5 image/mask pairs that contain at least two classes
tests/
  test_data.py     loader tests (skip when the dataset is absent)
  test_metrics.py  IoU on hand-worked examples (no data needed)
  test_model.py    model output shapes (no data needed)
  test_dataset.py  dataset modes, crops, flips, Dice loss on synthetic data
results/           JSON written by train.py
devlog/         short daily notes — what ran, the number, what broke
checkpoints/    saved model weights (not committed — large files)
```

---

## Reproducing

```bash
pip install -r requirements.txt

# download AI4Mars from https://zenodo.org/records/15995036
# unpack to data/ai4mars-dataset-merged-0.6/  (or set AI4MARS_ROOT to where it is)

pytest tests/                         # data tests skip if the dataset isn't there
python scripts/visualise_pairs.py     # sanity check: 5 image/mask pairs
python scripts/floor_baseline.py      # the floor: predict bedrock everywhere
python scripts/train.py               # train; picks the epoch on val, writes results/
python scripts/predict_figure.py checkpoints/baseline/epoch03.pt   # prediction figure
```

---

## Data

[AI4Mars](https://zenodo.org/records/15995036) (NASA JPL): crowd-labelled Mars rover images for terrain classification, licensed CC BY 4.0 on Zenodo. Not committed to this repo (about 16 GB).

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

MIT. See [LICENSE](LICENSE). The AI4Mars dataset is CC BY 4.0 and is not covered by this licence.
