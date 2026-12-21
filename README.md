# GeoGuesser: guess where a photo was taken

Give it a street-level photo and it guesses:

- the **latitude and longitude** where the photo was taken,
- a **radius in km** around that guess (the true spot is inside this circle about 80% of the time),
- the **country**.

It runs fully offline once the model files are downloaded: no reverse image search and no map APIs.

**On 6,171 test photos it had never seen:** half the guesses are within **95 km** of the true spot, 27% are
within 25 km, and the country is right **81%** of the time.

![Architecture](assets/architecture.png)

## Contents

- [What's in the repo](#whats-in-the-repo)
- [Run inference on your own photos](#run-inference-on-your-own-photos)
- [Train the whole pipeline from scratch](#train-the-whole-pipeline-from-scratch)
- [How it works (short version)](#how-it-works-short-version)
- [Results](#results)
- [Using Kaggle](#using-kaggle)
- [Data and licences](#data-and-licences)

## What's in the repo

```
GeoGuesser/
├── notebooks/
│   ├── 1_build_dataset.ipynb        builds the dataset (images.csv, geocells, split) from the raw photos
│   ├── 2_train_pipeline.ipynb       trains every model file from scratch, final settings only
│   ├── 3_inference.ipynb            runs the trained model on a folder of photos
│   └── experiments/                 the exact experiment notebooks we ran (see results/ablations.md)
│       ├── 1_loss_experiments.ipynb
│       ├── 2_lora_finetune.ipynb
│       ├── 3_prediction_experiments.ipynb
│       └── 4_final_model.ipynb
├── model/                           the trained model, ready to use (about 11 MB)
│   ├── lora_adapter.pt              small extra weights for CLIP (LoRA)
│   ├── head.pt                      picks the most likely geocells
│   ├── radius_net.pt                decides the size of the circle
│   ├── geocell_summary.csv          the 1,922 geocells (regions of the world)
│   └── config.json                  every setting the notebooks need, plus our val and test scores
├── data/
│   ├── sample/images/               50 random photos from our test set
│   ├── sample/labels.csv            their true locations and countries
│   └── admin_maps/                  country and state borders (Natural Earth)
├── results/
│   ├── sample_predictions.csv       our model's output for the 50 sample photos (+ _map.png)
│   ├── metrics.md                   test and val scores
│   └── ablations.md                 everything we tried, what worked and what didn't
├── docs/pipeline.md                 step-by-step explanation of the pipeline
├── assets/                          pictures used in the docs
├── requirements.txt
└── LICENSE                          MIT
```

**All trained weights are in `model/`**, so you can run inference straight away without training anything.
The only piece that is not in the repo is the **retrieval index** (161 MB, too big for GitHub). It lives in the
public Kaggle dataset
[`divyantjayakumar/geoguesser-model-retrieval`](https://www.kaggle.com/datasets/divyantjayakumar/geoguesser-model-retrieval)
and the inference notebook downloads it for you.

## Run inference on your own photos

Use **`notebooks/3_inference.ipynb`**. It works on Kaggle, on Colab or on your own computer. A GPU is not needed:
50 photos take about a minute on a normal CPU.

### Steps

1. **Put your photos in `data/sample/images/`.** Any `.jpg`, `.jpeg`, `.png`, `.webp` or `.bmp` works, and they
   don't need labels. The folder already holds 50 test photos, so you can also run it as it is first.
   (To use a different folder, change `IMAGES_DIR` in the first code cell.)
2. **Run all cells.** The first time, it downloads CLIP (about 1.7 GB) and the retrieval index (161 MB), so it
   needs internet.
3. **Open the results: `results/predictions.csv`** inside the repo folder.
   - On your own computer: `GeoGuesser/results/predictions.csv`.
   - On Kaggle: the notebook clones the repo into `/kaggle/working/GeoGuesser`, so the file is at
     `/kaggle/working/GeoGuesser/results/predictions.csv`. Find it in the **Output** panel on the right and click
     download.
   - A world map of the guesses is saved next to it as `results/predictions_map.png`.

### What's in `results/predictions.csv`

One row per photo:

| Column | Meaning |
|---|---|
| `image_id` | the photo's file name |
| `pred_latitude`, `pred_longitude` | the guessed location |
| `pred_radius_km` | the radius of the circle around the guess |
| `pred_country` | the guessed country |

If you also give the true locations (next section), it adds:

| Column | Meaning |
|---|---|
| `true_latitude`, `true_longitude`, `true_country` | the real location and country |
| `error_km` | distance between the guess and the real location |
| `country_correct` | `True` if the guessed country is right |
| `inside_radius` | `True` if the real location is inside the circle |

### Optional: compare with the true locations

Put a `labels.csv` next to the images folder (default: `data/sample/labels.csv`) with the columns
`image_id, latitude, longitude` and, optionally, `country`. `image_id` is the file name, for example
`img_000123.jpg`.

- If `labels.csv` lists **every** photo in the folder, the extra columns above are filled in and the notebook prints
  the median error, the share within 25 km, the country accuracy and the share inside the circle.
- If it doesn't match the photos (missing photos, wrong names), it is **ignored** and the notebook just makes the
  predictions.
- If there is no `country` column, the country is looked up from the true point using the borders in
  `data/admin_maps/`.

The repo already includes our results for the 50 sample photos in
[`results/sample_predictions.csv`](results/sample_predictions.csv), so you can compare your run with ours. On these
50 photos: median error 97 km, 36% within 25 km, country right 90%, true spot inside the circle 80%.

![Guesses for the 50 sample photos](results/sample_predictions_map.png)

_Green = true spot, red = guess, grey line = the error._

### If the retrieval index can't be downloaded

The notebook still works. It uses the centre of the most likely geocell instead, which is a little less accurate
(test median 107 km instead of 95 km). You can also turn retrieval off yourself with `USE_RETRIEVAL = False`.

## Train the whole pipeline from scratch

Use **`notebooks/2_train_pipeline.ipynb`**. It rebuilds every file in `model/` with our final settings.

- **Where:** Kaggle, with **GPU T4 x2** and **Internet** turned on, and the dataset
  [`divyantjayakumar/consolidated-dataset-geoguesser`](https://www.kaggle.com/datasets/divyantjayakumar/consolidated-dataset-geoguesser)
  attached.
- **How long:** about 7 to 8 hours. Most of it is the LoRA fine-tuning (about 5 hours). Start it with
  **Save Version > Save & Run All** so it keeps running after you close the tab.
- **If it stops:** attach the notebook's own output as an input and run it again. Every step skips itself when its
  files are already there.
- **Quick check:** set `MODE = "smoke"` to run every step on a few thousand photos in about 20 minutes.
- **Output:** a `model/` folder in the notebook's output (`/kaggle/working/model/`). Download it and replace the
  repo's `model/` folder with it.

To start from raw photos instead of our dataset, first run **`notebooks/1_build_dataset.ipynb`**. It matches each
photo to a country and state, builds the geocells and makes the train / val split.

The notebooks in `notebooks/experiments/` are the exact runs that led to the final settings. They are kept as a
record; you don't need them to train or use the model.

## How it works (short version)

1. **CLIP** (`openai/clip-vit-large-patch14-336`) turns the photo into 768 numbers that describe what it looks like:
   road markings, plants, buildings, signs, light.
2. We **fine-tuned CLIP with LoRA**: small extra weights in the last 8 of its 24 layers, trained on 105k geotagged
   photos. The original CLIP weights are not changed.
3. The **head** reads the 768 numbers and gives a probability for each of **1,922 geocells**. Geocells are regions
   made from country and state borders, with big regions split up so each has a similar number of photos.
4. **Retrieval:** in the 5 most likely geocells, find the 5 training photos that look most like this one, and
   average their real locations. Photos that look more alike, and sit in more likely cells, count more.
5. **Radius:** a small network looks at 18 simple numbers about how sure the model is (how peaked the probabilities
   are, how far apart the top cells are, how big the cell is, how close the neighbours are) and picks a circle that
   should contain the true spot 80% of the time.

The full explanation, with every setting, is in [`docs/pipeline.md`](docs/pipeline.md).

## Results

Test set: 6,171 photos that were never used for training or for choosing settings, scored once at the end.

| Model | Median error | 90% of errors below | Within 25 km | Country right | True spot inside circle | Median radius |
|---|---|---|---|---|---|---|
| Frozen CLIP + head (before LoRA) | 116 km | 1,189 km | 23.8% | 78.2% | 84.2% | 408 km |
| LoRA + centre of top geocell | 107 km | 926 km | 24.6% | 80.9% | 86.1% | 389 km |
| **LoRA + retrieval + radius network (final)** | **95 km** | **865 km** | **27.4%** | **80.9%** | **80.2%** | **252 km** |

The old version of this repo (frozen CLIP, 2,005 geocells, 12.6k val photos) had a median error of 173 km.

- [`results/metrics.md`](results/metrics.md): all the numbers, on val and test.
- [`results/ablations.md`](results/ablations.md): every experiment, including the ones that didn't help.

## Using Kaggle

Kaggle gives you free online notebooks that run on their computers, with free GPUs (about 30 hours a week). You
need a free account; to use the GPU and internet you also need to verify a phone number.

- **A Kaggle notebook** remembers its settings: which datasets are attached (they appear under `/kaggle/input/`),
  whether the GPU is on, and whether internet is on.
- **Published (public) notebooks** can be opened by anyone, who sees the code and the output of its last run.
- To run one yourself, click **Copy & Edit**. That makes your own private copy with the same datasets and settings,
  and then you click **Run All**.
- Everything the notebook writes goes to `/kaggle/working`. You see these files in the **Output** panel on the right
  and can download them. If you use **Save Version**, Kaggle runs the whole notebook in the background and keeps its
  output for good.
- Nothing is sent back to GitHub. To update the repo, download the output and commit it yourself.

Ready-to-run Kaggle copies of the notebooks:

| Notebook | Open on Kaggle | Needs |
|---|---|---|
| `3_inference.ipynb` | [geoguesser-inference](https://www.kaggle.com/code/divyantjayakumar/geoguesser-inference) | Internet on, GPU optional |
| `2_train_pipeline.ipynb` | [geoguesser-train-pipeline](https://www.kaggle.com/code/divyantjayakumar/geoguesser-train-pipeline) | GPU T4 x2, internet on |
| `1_build_dataset.ipynb` | [geoguesser-build-dataset](https://www.kaggle.com/code/divyantjayakumar/geoguesser-build-dataset) | internet on |

You can also bring any notebook from this repo into Kaggle yourself: **File > Import Notebook**, paste the
notebook's GitHub link, then attach the datasets it needs with **Add Input**.

## Data and licences

- **Photos:** 123,428 street-level photos from two Kaggle sources, combined in
  [`consolidated-dataset-geoguesser`](https://www.kaggle.com/datasets/divyantjayakumar/consolidated-dataset-geoguesser):
  [`sylshaw/streetview-by-country`](https://www.kaggle.com/datasets/sylshaw/streetview-by-country) (Google Street
  View captures) and a cleaned subset of the
  [`geolocation-prediction`](https://www.kaggle.com/competitions/geolocation-prediction) competition data. The 50
  photos in `data/sample/` come from these sources.
- **Borders:** [Natural Earth](https://www.naturalearthdata.com/) (public domain).
- **Licence:** the code, the trained weights, the embeddings and the geocells are MIT licensed (see `LICENSE`). The
  photos and their coordinates belong to their original owners and stay under the original sources' terms. If you
  own an image and want it removed, please open an issue.

## Tech stack

PyTorch, Hugging Face Transformers (CLIP), GeoPandas and Shapely, scikit-learn, Natural Earth borders, Matplotlib,
Kaggle.

## Background

This started as an entry to an IIT Madras AI GUILD Kaggle geolocation hackathon, where the rules were: free-tier
compute only and no internet at prediction time. This repo is the cleaned-up and improved version of that work.
