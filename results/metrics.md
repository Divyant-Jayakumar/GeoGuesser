# Results

All numbers are distances in km between the guess and the true location, measured along the Earth's surface.

- **Coverage** = the share of photos whose true location is inside the predicted circle.
- **Country right** = the country of the top geocell matches the photo's real country.
- The **test set** (6,171 photos) was never used for training or for choosing any setting, and was scored once at
  the very end. The **val set** (12,343 photos) was used to pick the best epoch and the prediction settings, so its
  numbers are slightly optimistic.

## Test set (final)

| Model | Median | Mean | 90th pct | Within 1 km | Within 25 km | Within 200 km | Within 750 km | Country right | Coverage | Median radius |
|---|---|---|---|---|---|---|---|---|---|---|
| Frozen CLIP + head, top cell centre | 116.2 | 687 | 1,189 | 1.3% | 23.8% | 60.7% | 85.4% | 78.2% | 84.2% | 408 |
| LoRA + head, top cell centre | 107.0 | 586 | 926 | 1.4% | 24.6% | 63.1% | 87.8% | 80.9% | 86.1% | 389 |
| **LoRA + retrieval + radius network (final)** | **94.8** | **548** | **865** | **3.1%** | **27.4%** | **65.8%** | **88.6%** | **80.9%** | **80.2%** | **252** |

What this means in plain words:

- Half of all guesses are within 95 km of the true spot, and 27% are within 25 km.
- The country is right for 4 out of 5 photos.
- The circle contains the true spot 80.2% of the time, right on its 80% target, and is a third smaller than the
  circle from the simple radius formula (252 km vs 389 km).

### Error spread (final model, test)

| Percentile | Error |
|---|---|
| 25th | 20.9 km |
| 50th (median) | 94.8 km |
| 75th | 303.7 km |
| 90th | 864.5 km |
| 95th | 1,969.3 km |

The mean (548 km) is much bigger than the median because a small share of guesses are very wrong, for example
picking a similar-looking place on another continent. The median is the better single number for a typical photo.

## Val set, step by step

How each change moved the val median (12,343 photos):

| Step | Median | 90th pct | Country right | Coverage | Median radius |
|---|---|---|---|---|---|
| Old repo model (frozen CLIP, 2,005 cells, old loss) | 173.3 _(different val set of 12,606 photos)_ | 1,413 | 71.8% | 70.3% | 331 |
| Frozen CLIP + head, new dataset and new loss | 120.4 | 1,154 | 78.3% | 83.5% | not tuned |
| + LoRA fine-tuning | 112.2 | 950 | 80.4% | 85.8% | |
| + retrieval (top 5 cells, 5 neighbours) | 101.5 | 879 | 80.4% | | |
| + radius network at 80% (5-fold CV on val) | 101.5 | 879 | 80.4% | 80.0% | about 252 |

## Training runs

| Run | Time on Kaggle (2 x T4) |
|---|---|
| Frozen CLIP embeddings, 123k photos at 336 and 224 px | part of a 72 min run |
| One head on frozen embeddings | 1.5 to 3 min |
| LoRA fine-tuning, 5 epochs | 4 h 57 min |
| LoRA embeddings for all photos | about 40 min |

## Reproducing these numbers

- **Test and val numbers:** run `notebooks/2_train_pipeline.ipynb` (writes `test_metrics.csv` and `model/config.json`).
  `model/config.json` in this repo already contains the exact test numbers above under `"test"`.
- **The 50 sample photos:** run `notebooks/3_inference.ipynb` and compare `results/predictions.csv` with
  `results/sample_predictions.csv`. With only 50 photos the numbers move around a lot, so don't expect them to match
  the test set exactly.
