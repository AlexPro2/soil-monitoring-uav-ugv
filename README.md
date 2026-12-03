# Information-entropy soil monitoring

Computational implementation of information-entropy coordination of aerial and ground robotic platforms for soil monitoring.

## Run

```bash
python -m pip install -r requirements.txt
python route_planning.py
python experiment.py
```

`route_planning.py` reconstructs a model probability field from 21 manually transcribed crater annotations, computes Shannon entropy, expected information gain and spatial utility, and constructs a closed route using greedy insertion and 2-opt under a budget of 300 grid units.

`experiment.py` evaluates 100 synthetic configurations with uniformly sampled centers and resampled crater radii from the demonstration image (NumPy seed 42). Sensor sensitivity and specificity are both 0.9. The entropy curves represent expected marginal entropy of 18 candidate cells, not measured field entropy.

Outputs are written to `results/`. The demonstration route visits 17 points, has length 274.4743 and spatial utility 101.3959. The synthetic experiment yields mean entropy reduction 35.5119%, mean route length 286.3537 and mean coverage 12.87 points.

The included image is the demonstration input, not the full satellite dataset. Confirm redistribution rights before publishing it. Routes are computational examples, not validated field navigation plans.
