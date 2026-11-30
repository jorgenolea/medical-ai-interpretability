# Data audit (exploratory, read-only)

Status: exploratory. Run on the EC2 instance on 2026-11-30 with throwaway code
(a temporary venv, nothing written to the repo, S3 or `~/downloads`). These numbers
are NOT results and must not be quoted in the README or report. The final
deduplication and matching must be redone by a tracked, tested script whose run is
logged to MLflow (CLAUDE.md rules 1 and 6). Use this document to design that script.

## 1. Kaggle (primary dataset, Nickparvar)

Verified:
- Layout matches PROTOCOL.md: `Training/` and `Testing/`, each with `glioma`,
  `meningioma`, `notumor`, `pituitary`.
- 7,200 files, all `.jpg`, none unreadable.
- Exactly 1,400 images per class in Training and 400 per class in Testing.
- Modes: 3,067 L, 4,129 RGB, 3 RGBA, 1 P. Convert everything to one mode explicitly.
- 447 distinct sizes. Most common: 512x512 (5,014), 225x225 (338), 630x630 (90),
  201x251 (57), 228x221 (51). Many images are not square.

Not verified:
- Kaggle dataset version number. The `Version` row in `data/MANIFEST.md` is still a
  placeholder and must be filled in from the Kaggle page.
- My recollection that the original Kaggle release had about 7,023 images with
  unequal class sizes. The perfectly round counts above suggest this is a curated or
  newer version (possibly padded with duplicates), but this is a guess.

### Duplicates inside Kaggle (pHash, 64-bit, `imagehash.phash(im.convert("L"))`)
- 1,580 of 7,200 images (21.9%) have another image with an identical hash (distance 0).
- For 855 of those 1,580, the twin is in the other original split
  (Training vs Testing). Using Kaggle's own split would therefore leak
  training images into the test set.
- Only distance 0 was measured inside Kaggle. Near-duplicates (distance > 0) were
  not measured.

Implication: PROTOCOL.md Sections 2-3 (pool Training+Testing, pHash dedup, cluster-level
split) are necessary. This is handled in data preparation, before any training, and the
split is frozen in `data/splits/split_v1.csv`.

## 2. Figshare (auxiliary, Cheng et al., record 1512427 v8)

Verified:
- 3,064 `.mat` files in 4 zips (766 each): meningioma 708, glioma 1,426, pituitary 930.
  No "no tumor" class, so masks exist for 3 of the 4 classes only.
- Format is MATLAB v7.3 (HDF5). `scipy.io.loadmat` cannot read it. `h5py` is required.
  `h5py` is NOT in `environment.yml`. Adding it is a new dependency and needs the
  user's approval first.
- Fields per file: `cjdata.label`, `.PID` (patient ID), `.image`, `.tumorBorder`,
  `.tumorMask`.
- Label codes: 1 = meningioma, 2 = glioma, 3 = pituitary. Map by name, never by
  position against Kaggle's class folders.
- The dataset README converts images with min-max scaling to uint8:
  `uint8(255/(max-min)*(im-min))`. The audit used the same.
- Within a zip, file order is not numeric (`767-1532.zip` starts with `1000.mat`).
  Never rely on order.

### Figshare <-> Kaggle overlap (nearest Kaggle neighbour per Figshare image)
Distance histogram (Hamming distance to nearest Kaggle image):

| distance | Figshare images |
|---|---|
| 0 | 1,475 |
| 1-2 | 310 |
| 3-4 | 84 |
| 5-6 | 226 |
| 7-8 | 426 |
| 9+ | 543 |

At distance <= 4 (a reporting threshold only, NOT the protocol's T): 1,869 of 3,064
Figshare images matched (61.0%).
- By class: meningioma 664/708 (94%), pituitary 818/930 (88%), glioma 387/1426 (27%).
- Class disagrees between the two datasets for 19 of the 1,869 matches (1,850 agree).
- Matched Kaggle images: 1,657 in Training, 212 in Testing (original folders).
- All 1,869 matches only appeared after TRANSPOSING the Figshare image. The raw
  `.mat` array is stored rotated relative to Kaggle's jpgs (HDF5/MATLAB axis order).
  Any code that uses Figshare masks must apply the same transpose to image and mask.

Caveats:
- This is nearest-neighbour per Figshare image, so several Figshare images may map to
  the same Kaggle image (many-to-one). The number of distinct matched Kaggle images
  was not computed.
- 652 images fall in distance 5-8, an ambiguous zone that has not been inspected.
- Not checked: whether the 19 disagreements are label errors or false matches.

Implication: mask-based Grad-CAM analysis (PROTOCOL.md Section 8) is possible for about
60% of Figshare images, but glioma coverage is low. The final number of test images
with masks depends on the split and on T, and must be computed after the split is
built. Report it honestly in the interpretability section.

## 3. Open decisions (the user decides; update PROTOCOL.md only with approval)

1. Resize policy for non-square images (stretch vs pad with aspect ratio preserved).
   PROTOCOL.md says only "resize to 224x224".
2. Dedup threshold T: choose by manually inspecting image pairs at several distances
   (especially 1-8). Save the inspected examples as evidence.
3. How to resolve the 19 class disagreements (inspect, then drop or trust Kaggle).
4. Whether to use Figshare `PID` to group Kaggle images by patient. This would change
   the protocol (cluster definition), so it requires explicit approval.
5. Whether to add `h5py` to `environment.yml` (needed to read Figshare).

## 4. Requirements for the data-preparation code

- One script in `scripts/`, shared logic in `src/`, parameters (T, seed, split
  ratios, resize policy) in `configs/*.yaml`, nothing hard-coded.
- Pool Kaggle Training+Testing, compute pHash, cluster images with distance <= T
  (clusters, not pairs, so chains such as A~B~C stay together), then split at
  cluster level, stratified by class, 70/15/15, seed 0. Write `data/splits/split_v1.csv`.
- Tests in `tests/` for the splitting: no cluster spans two splits; each image appears
  exactly once; class proportions are close to 70/15/15; the split is reproducible
  from the seed.
- Figshare matching is a separate step with its own logged output (a mapping file
  from Figshare id to Kaggle image id, with distance and class agreement).
  It must apply the transpose.
- Log config, seed, git commit hash, counts (images before and after dedup,
  clusters, per-split and per-class counts, number of Figshare matches) and
  the output CSVs to MLflow.
- Raw data in S3 `data/raw/` is read-only. Read from it or from `~/data`, and never
  write there.
- Never touch the test set to tune T or the resize policy. Decisions about T use
  pair inspection and cluster statistics only, not model performance.
