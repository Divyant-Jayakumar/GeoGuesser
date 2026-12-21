# What we tried

Every experiment, in the order we ran it, with what we kept and why. All numbers are **val** medians in km unless it
says test. The notebooks are in `notebooks/experiments/`.

**A note on noise:** training the same setup twice with different random seeds moved the val median by 3.6 to
6.6 km. So any difference smaller than about 5 km is not a real difference.

## 1. Dataset: 19k photos to 123k photos

The first version was trained on about 19k photos. We combined two Kaggle sources into one dataset of 123,428
photos, matched every photo to a country and state with the Natural Earth borders, and rebuilt the geocells from
scratch (1,922 cells instead of 2,005). This is the biggest single reason the median dropped from 173 km.

**Leakage check:** 2.7% of val photos have a train photo within 100 m, and 21% within 1 km (street view photos are
often taken in a row along the same road). We kept them, but checked every later gain with those photos left out
(see retrieval below).

## 2. Loss fixes (`1_loss_experiments.ipynb`)

The original loss had a few problems, all fixed before the experiments:

- **Smoothing from the true point**: the soft classification target is now based on the distance from the photo's
  real location, not from the centre of its cell.
- **Distance term scaled**: it was in raw km, so it was about 1,000 times bigger than the other terms and drowned
  them out. Now it is divided by 1,000 km.
- **Radius term can't bend the probabilities**: the calibration term used to send gradients into the head; now it
  only trains the two radius numbers.
- **Radius always positive** (softplus), and a better optimiser (AdamW with warm-up, cosine decay and early stopping).

| Setup | Val median |
|---|---|
| Old loss, 224 px | 193.6 |
| New loss, 224 px | 128.1 |
| **New loss, 336 px** | **120.7** |

**Kept:** the new loss. It cut the median by a third.

## 3. Photo size: 224 px vs 336 px

| CLIP model | Val median | 90th pct |
|---|---|---|
| `clip-vit-large-patch14` (224 px) | 128.1 | |
| **`clip-vit-large-patch14-336` (336 px)** | **120.7** | **1,168** |

**Kept:** 336 px. It is 7 km better, which is more than the seed noise. 336 px is slower, but it was worth it.

## 4. Loss weights (frozen CLIP, one change at a time)

| Change from the default | Val median |
|---|---|
| Default (distance 0.5, country 0.5, tau 100 km) | 120.7 (336 px), 128.1 (224 px) |
| Distance weight 0 (2 seeds, 224 px) | 126.5 / 122.9 |
| Distance weight 0.25 (2 seeds, 224 px) | 127.6 / 126.9 |
| Smoothing tau 50 or 75 km (224 px) | no change |
| Country weight 0 (224 px, 1 seed) | 135.7 |

- **Distance term:** removing it gave about the same median (within noise), but coverage of the simple radius fell
  from 81% to 71%, because the probabilities became more peaked and over-confident. It mainly keeps leftover
  probability close to the right region. **Kept** at 0.5.
- **Smoothing tau:** no effect. **Kept** at 100 km.
- **Country term:** the single 224 px run made it look important (135.7 km without it), but see the next section.

## 5. Country term, checked properly (`4_final_model.ipynb`)

At 336 px with 2 seeds each:

| Loss | Seed 42 | Seed 43 | Mean | Country right |
|---|---|---|---|---|
| Default (country 0.5) | 120.7 | 114.1 | 117.4 | 78.7% |
| Country weight 0 | 115.8 | 117.5 | 116.6 | 77.8% |

The country term makes **no real difference** to the median and adds about 1 point of country accuracy. The earlier
single-seed result was noise. **Kept** at 0.5, since it does no harm.

## 6. LoRA fine-tuning (`2_lora_finetune.ipynb`)

Until now CLIP was frozen and only the head learned. With LoRA we let CLIP adjust too.

- **Setup:** r = 8, alpha = 16, on `q_proj`, `k_proj`, `v_proj`, `fc1`, `fc2` in the last 8 of 24 layers, trained
  with the head for 5 epochs (about 5 hours on 2 x T4). No flips, light random crops.
- We first ran a short timing run (200 steps) to check speed and memory before the full run.

| Epoch | Val median | 90th pct | Country right | Coverage |
|---|---|---|---|---|
| 0 (frozen CLIP) | 120.4 | 1,154 | 78.3% | 83.5% |
| 1 | 119.3 | 1,141 | 78.7% | 83.9% |
| 2 | 119.2 | 1,092 | 79.3% | 84.6% |
| 3 | 114.9 | 998 | 80.0% | 85.2% |
| 4 | 112.2 | 956 | 80.5% | 85.9% |
| **5 (kept)** | **112.2** | **950** | **80.4%** | **85.8%** |

**Kept.** The biggest gain is on the bad misses: the 90th percentile improved by 18%, the median by 7%. Epochs 4
and 5 are almost the same because the learning rate had decayed to nearly zero; a longer run might gain a little
more.

## 7. Turning probabilities into a point (`3_prediction_experiments.ipynb`)

The head gives a probability for each geocell. How should that become one point?

| Method | Val median | 90th pct | Within 25 km | Within 1 km |
|---|---|---|---|---|
| Centre of the top cell | 112.6 | 949 | 24.5% | 1.8% |
| A. Top-k blending (best: 3 cells within 250 km) | 108.7 | 947 | 23.3% | 0.9% |
| B. Retrieval, top 3 cells, 5 neighbours | 101.2 | 904 | 27.2% | 3.1% |
| **B. Retrieval, top 5 cells, 5 neighbours** | **101.5** | **879** | **26.8%** | **3.0%** |

- **A. Top-k blending:** average the centres of the top cells, weighted by probability, but only cells within D km
  of the top cell (so we never average Portugal with Brazil and land in the Atlantic). It helps only a little.
  **Dropped.**
- **B. Retrieval:** find the most similar training photos inside the top cells and average their real locations.
  Best settings: 5 neighbours, sharp weighting (`exp(similarity / 0.02)`), each neighbour also weighted by its cell's
  probability. Many settings landed within 1 km of each other, so the result is stable. **Kept**, with the top 5
  cells: the median is tied with top 3, and the 90th percentile is 25 km better.
- **Is retrieval just copying near-duplicates?** No. On val photos with no train photo within 100 m it still
  improves the median from 119.5 to 107.4 km.
- In the first version (19k photos) retrieval did slightly worse than the top cell. With 105k photos and a fine-tuned
  CLIP there are enough photos in each cell for it to work.

## 8. The radius (`3_prediction_experiments.ipynb`)

The radius should contain the true spot a chosen share of the time (the "coverage"), and be as small as possible
while doing that. All methods were scored with 5-fold cross-validation on val, with the retrieval point.

| Method | Aim 70% | Aim 80% | Aim 90% |
|---|---|---|---|
| Old formula, as trained | 87.7% at 402 km (not aimed at any target) | | |
| C. Formula refit on val | 70.6% at 205 km | 80.0% at 278 km | 90.1% at 424 km |
| D1. Network on the raw 1,922 probabilities, MSE | 65.2% at 165 km | 73.9% at 220 km | 84.0% at 327 km |
| D2. Same network, pinball loss | 67.1% at 183 km | 77.2% at 260 km | 86.9% at 394 km |
| **D3. Small network on 18 features, pinball loss** | 68.5% at 181 km | 78.4% at 250 km | **90.5% at 381 km** |

Each cell shows the coverage it actually reached and its median radius. First check that the coverage is close to
the aim, then the smaller radius wins.

- **C** (same formula, `a` and `b` refitted on val) hits every target exactly. A good, honest baseline.
- **D1 and D2** (big networks on raw probabilities, about 1.2M weights) always fall short of the target: their
  circles are too small, so they miss too often. The raw probabilities don't say which cells are far apart, and 12k
  val photos are not enough to learn that for 1.8 million pairs of cells.
- **D3** (about 5k weights) gets 18 numbers we compute ourselves: how sure the model is, the distances between the
  top cells, the probability within 100 to 2,500 km, the cell size, and how spread out the neighbours are. At equal
  coverage its circles are 6 to 10% smaller than C's. It lands about 1.5 points under target at 70% and 80%.
- **Kept:** D3 at **80%**, plus a small correction from cross-validation so it lands on 80% exactly. On test it
  reached **80.2% coverage with a 252 km median radius**.
- **Why the radius is fitted on val, not train:** the radius has to match the model's errors on photos it has never
  seen. On training photos the model is unusually accurate, so a radius fitted there comes out too small. The old
  formula was trained on training photos, which is why it didn't land on any chosen coverage.

## 9. Final test result

| Model | Test median | 90th pct | Within 25 km | Country right | Coverage | Median radius |
|---|---|---|---|---|---|---|
| Frozen CLIP + top cell centre | 116.2 | 1,189 | 23.8% | 78.2% | 84.2% | 408 |
| LoRA + top cell centre | 107.0 | 926 | 24.6% | 80.9% | 86.1% | 389 |
| **LoRA + retrieval + D3 radius** | **94.8** | **865** | **27.4%** | **80.9%** | **80.2%** | **252** |

Val and test agree (101.5 vs 94.8 km, and coverage 80.0% vs 80.2%), so the settings were not over-fitted to val.

---

## Earlier experiments (first version, about 19k photos, frozen CLIP)

### CLIP + DINOv2 combined

We joined CLIP and DINOv2 embeddings into one longer vector. It did worse than CLIP alone, most likely because the
two sets of numbers are on different scales and the doubled size made the head over-fit on that small dataset.
**Dropped.**

### SigLIP instead of CLIP

SigLIP was slightly worse than CLIP and slower to embed. **Dropped.**

### Radius straight from confidence

Our first radius came straight from the top-1 probability. Confidence barely tracked the real error: some photos
were off by more than 2,500 km while the model looked very sure. This is why every later radius uses how spread out
the probabilities are, not just the top-1 probability.

### Radius multiplier after training

We tried scaling the radius by a fixed number after training to hit a coverage target. It was hard to justify
without the competition's scoring formula, so we removed it. The radius network (section 8) now does this job
properly, fitted on photos the model has not seen.

## Ideas not tried yet

- A longer LoRA run (8 to 10 epochs): the error was still falling at epochs 3 and 4.
- LoRA on more layers, or a larger r.
- A head that also predicts an offset inside the cell, instead of relying on retrieval for fine detail.
