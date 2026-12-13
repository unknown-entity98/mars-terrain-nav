# mars-terrain-nav

Terrain-aware rover navigation on real Mars imagery, built in public.

**Pipeline:** camera image -> terrain segmentation -> traversal cost map -> A* path planner -> (later) ROS 2 node + simulation.

Why: autonomous navigation (terrain classification, path planning, obstacle avoidance) is the kind of problem student space and robotics teams work on. This repo is a from-scratch, measured version of it. Every claim here comes with a number or a script you can run.

## Status

- [ ] 1. Terrain segmentation baseline (per-class IoU)
- [ ] 2. Segmentation -> traversal cost map
- [ ] 3. A* planner on the cost map (path cost, failure cases)
- [ ] 4. ROS 2 wrapper + simulation demo
- [ ] 5. Write-up, results chart, demo video

## Results

None yet. Numbers go here as each step is finished, including the ones that look bad.

## Data

[AI4Mars](https://zenodo.org/records/15995036) (NASA JPL): crowd-labelled Mars rover images for terrain classification. Not committed to this repo; see `data/README.md` once added.

Attribution: Swan et al., "AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars", CVPR Workshops 2021.

## Devlog

Short daily notes in [`devlog/`](devlog/): what I tried, the result (a number), and what broke.

## Setup

```bash
pip install -r requirements.txt
```

More here as the steps land.

## Licence

MIT. See [LICENSE](LICENSE). The AI4Mars dataset has its own terms and is not covered by this licence.
