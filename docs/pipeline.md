# How the pipeline works

This page walks through every step, from raw photos to a guess with a circle around it. The code for each step is
in the notebook named in brackets.

## Overview

```
photo ──> CLIP + LoRA ──> 768 numbers ──> head ──> probability for each of 1,922 geocells
                               │                              │
                               └──── retrieval: 5 most similar training photos in the top 5 cells
                                                              │
                                         guess = weighted average of their real locations
                                                              │
                                  radius network (18 numbers about how sure we are) ──> radius in km
```

## 1. The dataset (`1_build_dataset.ipynb`)

- **123,428 photos** from two sources:
  - `sylshaw/streetview-by-country` on Kaggle (Google Street View captures, about 104k photos),
  - a cleaned subset of the `geolocation-prediction` competition data (about 19k photos).
- Every photo is renamed `img_000001.jpg`, `img_000002.jpg`, ... and gets its **country** and **state/province**
  from the Natural Earth borders: the country whose outline contains the point, or the nearest one if none does
  (for example just off the coast). Photos more than 10 km from any country are dropped.
- **Geocells** (the regions the model chooses between) are built from those borders:
  1. Start from the states/provinces of each country.
  2. Merge small ones (inside the same country, never across a border) until each has at least 30 photos.
  3. Split any region with more than 150 photos into smaller groups of nearby photos (OPTICS clustering). Anything
     still over 150 is cut in two again and again until it fits.
  - Result: **1,922 geocells**. For each one, `geocell_summary.csv` stores its centre and its size (how far its
    photos are from the centre).
- **Split:** 85% train, 15% val, per source and spread across the geocells (seed 42). The training notebook then
  moves 5% of all photos from val into a **test** set: 104,914 train, 12,343 val, 6,171 test.
- **Leakage check:** 2.7% of val photos have a train photo within 100 m, and 21% within 1 km (street view photos are
  often taken close together). We checked that the gains below still hold when those photos are left out.

## 2. Photos to numbers: CLIP (`2_train_pipeline.ipynb`, steps 3 and 4)

- We use `openai/clip-vit-large-patch14-336`, a model trained on 400 million image and caption pairs. It turns a
  336 x 336 photo into **768 numbers** (an "embedding") that describe what it shows.
- The numbers are scaled to length 1, so two photos can be compared with a simple dot product (cosine similarity).
- Photos are resized and centre-cropped the same way CLIP was trained.

## 3. The head: which geocell?

- A small network on top of the 768 numbers: 768 -> 512 -> 512 -> 1,922, with ReLU and 20% dropout.
- It outputs a probability for every geocell.
- It also has two numbers `a` and `b` for a simple radius formula, `radius = a x spread + b`, where `spread` is the
  probability-weighted distance from the top cell to all the other cells. This formula is only used while training
  and as a fallback; the final radius comes from the radius network (step 7).

### The loss (what the head is trained to do)

Four parts, added together with weights:

| Part | Weight | What it does |
|---|---|---|
| Soft classification | 1 | Like normal classification, but cells close to the true point also count as partly right. The target for each cell is `softmax(-distance / 100 km)`, measured from the photo's true point. |
| Expected distance | 0.5 | The probability-weighted distance from all cells to the true point, divided by 1,000 km. Pushes leftover probability towards the right region instead of far-away places. |
| Calibration | 1 | Trains `a` and `b` so the simple radius covers the true point, and punishes confident misses more. It does not change the probabilities. |
| Country | 0.5 | Rewards probability on cells in the right country. |

- **Training:** AdamW (learning rate 1e-3, radius numbers 1e-2, weight decay 1e-4), 3% warm-up then cosine decay,
  batch 256, up to 100 epochs. Val is checked after every epoch, the best epoch is kept, and training stops after 10
  epochs without improvement.
- This first head is trained on the **original (frozen) CLIP** numbers. It reaches 120 km median on val and is the
  starting point for LoRA.

## 4. LoRA fine-tuning (step 5)

CLIP was not trained for geolocation, so we adjust it a little.

- **LoRA** adds two small matrices `A` and `B` next to a weight matrix `W`: the layer computes `W x + (alpha / r) B A x`.
  `W` stays frozen; only `A` and `B` are trained. `B` starts at zero, so training starts exactly from the original CLIP.
- **Where:** the attention (`q_proj`, `k_proj`, `v_proj`) and feed-forward (`fc1`, `fc2`) layers of the **last 8 of
  CLIP's 24 layers**. The early layers see edges and textures, which are fine as they are; the late layers decide
  what the photo is "about", which is where geography matters.
- **Settings:** r = 8, alpha = 16, dropout 0.05. That is 4 MB of extra weights.
- **Trained together with the head**, with the same loss. Learning rates: LoRA 2e-4, head 5e-5 (it is already
  trained), radius numbers 1e-3. 5% warm-up then cosine decay, 5 epochs, gradient clipping at 1.0.
- **Photos:** random crops covering 70 to 100% of the photo, **no flips** (a flip would swap the driving side and
  mirror the text on signs).
- **Speed:** fp16 mixed precision, both T4 GPUs at once with `torchrun`, 32 photos per GPU. About 1 hour per epoch.
- **Result:** val median 120.4 -> 112.2 km, and the 90th percentile 1,154 -> 950 km. Every epoch improved.

## 5. The retrieval index (step 6)

- The LoRA weights are added straight into CLIP's weights (`W + (alpha / r) B A`), so it runs as fast as the original.
- Every training photo is turned into 768 numbers with the fine-tuned CLIP. These numbers, with each photo's true
  location and geocell, make the **retrieval index** (104,914 photos, 161 MB in fp16).

## 6. The guess: retrieval inside the top geocells (step 7)

Taking the centre of the most likely cell has a limit: photos are a median 38 km from their cell's centre, so even a
perfect cell choice is off by that much. Retrieval fixes this.

1. Take the **5 most likely geocells**.
2. Among the training photos in those cells, find the **5 that look most like** this photo (highest cosine
   similarity).
3. Give each neighbour a weight `exp(similarity / 0.02) x probability of its cell`, and normalise the weights.
4. The guess is the **weighted average of their real locations**, taken on the globe (as 3D points) so that, for
   example, averaging across the date line works.

## 7. The radius network (step 7)

- A small network: 18 inputs -> 64 -> 64 -> 1, with ReLU and 10% dropout.
- **The 18 inputs** are simple numbers we compute ourselves:
  - how sure the model is: top-1 probability, sum of the top 3 and top 5, entropy;
  - geography: the spread of the probabilities around the guess, the distances from the top cell to cells 2 to 5,
    the probability within 100 / 500 / 1,000 / 2,500 km of the guess, the probability inside the top cell's country;
  - cell size: the top cell's 95th-percentile and largest distance from its centre;
  - retrieval: how spread out the 5 neighbours are, and how similar the best match is.
- **What it predicts:** the log of the radius. It is trained with a **pinball (quantile) loss** at 80%: misses
  push the radius up with weight 0.8 and hits push it down with weight 0.2, so it settles where 80% of photos are
  inside the circle.
- **Trained on val, not train.** The radius has to match the model's errors on photos it has *not* seen. On
  training photos the model is unusually accurate, so a radius learned there would be too small.
- **Correction:** we run 5-fold cross-validation on val to see how far the coverage lands from 80%, and shift the
  radius by that amount (here a factor of about 1.03).
- **Why features instead of the raw 1,922 probabilities:** the raw probabilities don't say which cells are far
  apart; the network would have to learn that from examples, and 12k val photos are too few for 1.8 million pairs of
  cells. With features, "the runner-up cell is 8,000 km away" is one input that means the same for every pair. See
  `results/ablations.md` for the comparison.

## 8. The test evaluation (step 8)

- The test set (6,171 photos) was not used for training or for any choice of settings.
- It was scored **once**, at the end. See `results/metrics.md`.

## 9. Inference (`3_inference.ipynb`)

The same steps for new photos: CLIP + LoRA -> head -> retrieval -> radius network. It reads everything from
`model/` and the retrieval index, and writes `results/predictions.csv`. If the retrieval index is not available it
falls back to the centre of the top geocell and the simple radius formula.
