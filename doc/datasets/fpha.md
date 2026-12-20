# FPHA (hand pose)

```{list-table}
:stub-columns: 1

* - Domain
  - skeleton (first-person hand actions)
* - Task(s)
  - fine classification (45 actions)
* - Covariance
  - 63×63 (21 joints × 3 coordinates, default) or 21×21 (joints, sum of the three coordinate blocks); n = frames of the sequence (7 to 1 151, median 77); Ledoit-Wolf only
* - Outputs
  - cov · mean · raw (frames × 63 coordinates)
* - Samples
  - 1 174 sequences of 1 175 (1 static sequence excluded)
* - Splits
  - `official` (within-subject, 480 / 120 / 574, validation held out from the official training part) · `cross_subject` = `recommended` (6 folds, fold 1: 806 / 183 / 185) · `random` (sample-level 70 / 10 / 20, ignores the groups, see {doc}`/guide/splits`)
* - Module
  - `spdnet_datasets.skeleton.fpha` (`fetch_fpha`, `FPHADataset`, registry name `fpha`)
```

```{dataset-preview} fpha
```

## Description and source

The First-Person Hand Action benchmark (FPHA) holds first-person RGB-D videos
of 6 subjects performing 45 actions with 26 objects, in three scenarios
(kitchen, office, social), with the 3D pose of the hand: the authors' motion
capture system infers the 21 joints of a hand model from 6 magnetic sensors by
inverse kinematics. Only the hand pose is used here: 21 joints in world
coordinates (mm). The RGB-D videos and the object
poses are not read.

- Reference: G. Garcia-Hernando, S. Yuan, S. Baek and T.-K. Kim,
  "First-Person Hand Action Benchmark with RGB-D Videos and 3D Hand Pose
  Annotations", *CVPR* 2018, pp. 409–419.
  doi:[10.1109/CVPR.2018.00050](https://doi.org/10.1109/CVPR.2018.00050)
- Source: gated Hugging Face repository
  [`KCVL/FPHA`](https://huggingface.co/datasets/KCVL/FPHA); code and
  instructions of the authors: <https://github.com/guiggh/hand_pose_action>.
- Licence: terms of the authors, no SPDX licence. Academic research only,
  non-commercial, **no redistribution and no modification** of the data,
  partially or entirely, without the authors' permission; cite the paper above.
  The loader therefore downloads the files with your own token, and neither the
  data nor any covariance derived from them is published by this project.

## Getting the data

Access: **gated** Hugging Face repository. Log in on the
[dataset page](https://huggingface.co/datasets/KCVL/FPHA), accept the terms
(automatic approval) and provide a read token (`HF_TOKEN`, or `hf auth login`;
see {doc}`/guide/fetch`). Without a local copy, `fetch_fpha()` downloads only
two files of a pinned revision of the repository (not the 28 GB of videos):
`Hand_pose_annotation_v1.zip` (28.9 MB) and `data_split_action_recognition.txt`,
into `<cache>/fpha/downloads/<revision>/`, and checks their sha256. Without a
token, or before the terms are accepted, `MissingCredentialsError` explains
what to do. Files downloaded by hand are given with:

```python
fetch_fpha(archive="~/Downloads/fpha")  # folder holding the zip and the split file
```

A local copy (`<data root>/SKELETON/FPHA`) holds the same two files; the zip is
read in place, without extraction.

## Raw data

`Hand_pose_annotation_v1.zip` holds one text file per sequence,
`Hand_pose_annotation_v1/Subject_<k>/<action>/<instance>/skeleton.txt`. Each
line is one frame: the frame index, then 63 values, the x, y, z coordinates (mm)
of the 21 joints in **joint-major** order (column `3j + d` is coordinate `d` of
joint `j`): the wrist, the MCP joint (base) of the thumb, index, middle, ring
and little fingers, then the PIP, DIP and TIP (fingertip) joints of each finger
(`fpha.JOINTS`). Sequences last 7 to 1 151 frames (median 77).

The zip holds 1 178 files: the 1 175 sequences of the split file and 3 empty
files that the split file does not list (`Subject_2/close_milk/4`,
`Subject_2/put_tea_bag/2`, `Subject_4/flip_sponge/2`); they are never read.

```{dataset-figure} fpha/raw_samples
```

## Classes

45 actions named after the folders (`open_juice_bottle`, `pour_milk`,
`write`, `high_five`, …), 23 to 33 sequences each, every action performed by
every subject (at least 3 sequences per subject and action). The split file
gives the same classes as 0-based indices.

```{dataset-figure} fpha/class_hist
```

```{dataset-figure} fpha/class_means
```

## Covariance construction

One covariance of the joint coordinates over the frames of each sequence,
estimated with **Ledoit-Wolf** (the only accepted `estimator`). In these
annotations the wrist and the five MCP joints form a rigid body: their pairwise
distances do not change within a sequence (standard deviation below 1e-4 mm),
so six directions of the 63 coordinates carry no variance (a likely effect of
the inverse kinematics on a hand model). The sample
covariance is therefore singular whatever the number of frames (structural rank
at most 57 of 63, 19 of 21): 89 % of the 63×63 sample covariances have a
smallest eigenvalue below 63 ε λ_max, and the others have a median κ of 4e13. The `n ≥ 2p`
rule of the other loaders is not applied, since the shrinkage handles short
sequences: 81 % of the sequences have fewer than 2p = 126 frames.

- `features="c63"` (default): the 63×63 covariance of the 21 joints × 3
  coordinates, in the joint-major order of the files. Median κ 1.6e3 (90 %
  quantile 5.5e3).
- `features="c21"`: the 21×21 joint covariance, the sum of the three
  per-coordinate blocks, each estimated with Ledoit-Wolf:
  `C21 = Σ_d LW(X[:, d::3])`. Median κ 7.3e2.

`mean` and `raw` are the 63 coordinates in both cases. One sequence,
`Subject_4/read_letter/3` (237 frames, test side of the official split), has
all its frames identical: its covariance is zero, so it is excluded and listed
in `dataset.excluded`. With `normalize=True` (default), the covariances are
multiplied by the scalar fitted on the training part (geometric mean of the
eigenvalues = 1).

```{dataset-figure} fpha/cov_samples
```

```{dataset-figure} fpha/eigen_spectrum
```

## Splits

- `split="official"` (default): the 600 training and 575 test sequences of
  `data_split_action_recognition.txt` (574 test sequences after the exclusion).
  The split is **within-subject**: every subject, and every one of the 270
  (subject, action) pairs, has sequences on both sides, so it estimates the
  accuracy on new executions by known subjects, not on new subjects. The
  authors give no validation set: 20 % of the official training sequences
  (120), stratified by class with seed 0, are held out as validation.
- `split="cross_subject"` (alias `"recommended"`): 6 folds grouped by subject.
  Fold `k` (`fold=1..6`) tests subject `k`, validates on subject `k % 6 + 1`
  and trains on the 4 others. The 45 actions appear in every role of every fold.

Groups are the subjects. The figure shows cross-subject fold 1.

```{dataset-figure} fpha/split_schema
```

### Use in the literature

- LieBN (Chen et al., ICLR 2024, arXiv:2403.11261) uses the 63×63 covariance
  and the official 600 / 575 split, following Wang et al. (2021).
- Riemannian residual networks (Katsman et al., NeurIPS 2023,
  arXiv:2310.10013) use correlation matrices of the 63 coordinates, with
  subjects 1–3 for training and 4–6 for validation: a different protocol.
- The Riemannian batch normalisation of Brooks et al. (SPDNetBN, NeurIPS 2019)
  does not use FPHA.

Results obtained with different splits are not comparable.

## Leakage risks and measures

| Risk | Measure | Residual |
|---|---|---|
| same subject in train and test (official split) | none in `official` (it is the protocol of the literature); `cross_subject` keeps subjects apart | **high** for `official`: optimistic compared with a new subject; none for `cross_subject` |
| same sequence on both sides | split file and folds are partitions of the sequences | none (tested) |
| validation drawn from the official training sequences | stratified by class, seed 0 | within-subject, like the official split |

## Supported tasks

- `task="fine"`: 45 actions. No coarse grouping is defined.
- `classes`, `max_classes` and `max_samples_per_class` are honoured;
  `drop_classes`, `merge_classes`; `balance="undersample" | "oversample" |
  "weights"` (training part only).

## Usage

```python
from spdnet_datasets.skeleton.fpha import FPHADataset

train = FPHADataset(subset="train")                                 # 63x63, official split
test = FPHADataset(subset="test", split="cross_subject", fold=2, features="c21")
```

<!-- covariance-series: generated section, edit write_sections.py -->
## Covariance series

FPHA has no covariance-series mode for now; the loader gives one covariance per
sequence. See {doc}`/series/index` for the datasets with series.
<!-- /covariance-series -->

## How to cite

````{admonition} If you use this dataset in a publication, cite
:class: tip

```{include} _cite/fpha.md
```
````
