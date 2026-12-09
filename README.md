# TabM Sharing-Location Study

Based on the research from TabM (Gorishniy, Kotelnikov & Babenko,
*TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*, ICLR 2025,
[arXiv:2410.24210](https://arxiv.org/abs/2410.24210)), this study asks one narrower question:
**inside a TabM ensemble, which layers should share their weight matrix, and which should
give every ensemble member its own?**

TabM trains k MLPs ("members") at once. In each linear layer, all members use the same
weight matrix W. Small per-member vectors make the members differ:

y_i = ((x_i ⊙ r_i) W) ⊙ s_i + b_i,  i = 1 … k

The final prediction is the mean of the k members. Sharing W keeps TabM small, while giving
every member its own W adds capacity and diversity. We test what happens when we stop
sharing W in individual layers, and whether it matters *which* layer.

All the code here is ours: four main files plus one test file. The official TabM code is
included as a git submodule in `tabm/`, pinned to commit `28e47ae`. Our code imports it and
never modifies it.

## What we compare

- **Model.** TabM with k = 32 members and 4 hidden layers of width 256. The first hidden
  layer is always shared.
- **Masks.** A three-letter mask sets hidden layers 2, 3 and 4 to **S** (one W shared by all
  members, i.e. standard TabM) or **U** (each member has its own W; r, s, b stay per-member
  as before). That gives 8 masks, from `SSS` (standard TabM) to `UUU`.
- **Main comparison.** SSU vs USS was fixed in advance. Both have exactly one unshared
  layer, so their parameter counts are equal; they differ only in *where* that layer sits.
- **Fair start.** For a given dataset and seed, every mask starts from the same official
  TabM initial weights. A U layer starts as k identical copies of the shared W, so at step 0
  every mask computes exactly the same function as standard TabM. Any difference comes from
  training alone.

Parameter counts on California:

| | SSS | one U (SSU, SUS, USS) | two U (SUU, USU, UUS) | UUU |
| --- | --- | --- | --- | --- |
| Total parameters | 0.30 M | 2.33 M | 4.36 M | 6.39 M |

**Datasets.** We use three datasets from the TabM benchmark, with the paper's
train/validation/test splits:

| Dataset | Task | Metric |
| --- | --- | --- |
| California Housing | regression | RMSE on the official target scale (lower is better) |
| Diamond | regression | RMSE on the official target scale (lower is better) |
| Churn | binary classification | accuracy (higher is better) |

## Experiments

The plan has 253 jobs in six groups:

| Group | Jobs | What it does |
| --- | --- | --- |
| E0 reproduction | 27 | Official MLP, TabM and TabM-packed configs × 3 datasets × seeds 0–2, to check our setup against the paper |
| E1 fixed setting | 72 | All 8 masks × 3 datasets × seeds 0–2, with the official per-dataset hyperparameters |
| E3 learning-rate screen | 72 | All 8 masks × 3 datasets with the learning rate × {1/3, 1, 3}, seed 1000; the best factor is picked on validation |
| E3 learning-rate confirm | 18 | SSU and USS with their picked learning rate, seeds 0–2 |
| E4 regularization screen | 40 | SSS, SSU, USS, UUU × 5 dropout/weight-decay settings on California and Churn, seed 1000 |
| E4 regularization confirm | 24 | The same 4 masks with their picked setting, seeds 0–2 |

**Training recipe.**
- Training follows the official TabM recipe: each member is trained with its own loss.
- Early stopping watches the ensemble's validation score, with patience 16.
- Gradients are clipped at 1.0.
- The base learning rate, dropout, weight decay and batch size come from the official TabM
  config of each dataset.

**Keeping the test set clean.**
- All choices are made on validation data only.
- The choices are written to `frozen_evaluation.json` before any test prediction is computed.
- Every test access is logged in `test_access_log.jsonl`.
- A training job's ID (run_id) is a fingerprint of its full specification, so identical jobs
  are trained only once: the 253 jobs needed 240 trainings.
- Comparisons are paired by seed. We report the mean of 3 paired differences with a 95%
  t interval.

## What we completed

- **All 253 planned jobs.** These needed 240 trainings and produced 132 final test models.
  The whole run took 13 h 24 min on a Mac CPU (FP32, 2 workers × 4 threads).
- **Results.** The tables, figures and an evidence bundle are in
  [reports/full/](reports/full/). Every checkpoint, prediction and log was also kept (22 GB),
  but these are too large for this repository.
- **Code clean-up.** The code was tidied afterwards: duplicate code was merged and the files
  were formatted to the TabM repository's style. Re-running the analysis on the new code
  reproduces the formal tables byte for byte, and old-vs-new training runs give identical
  outputs.
- **Tests.** 62 tests check the layer math, preprocessing, checkpoint resume and a full small
  pipeline.

### Main comparison: SSU vs USS

Test results on confirmation seeds 0/1/2 (mean ± sample SD):

| Fixed setting | SSU | USS | SSU − USS [95% t interval] |
| --- | --- | --- | --- |
| California RMSE | 0.45479 ± 0.00051 | 0.47107 ± 0.00240 | −0.01628 [−0.02123, −0.01132] |
| Diamond RMSE | 0.13700 ± 0.00069 | 0.13632 ± 0.00081 | +0.00067 [−0.00285, +0.00420] |
| Churn accuracy | 86.13% ± 0.13 pp | 85.47% ± 0.08 pp | +0.667 pp [+0.408, +0.925] |

- **Fixed setting.** On California and Churn, SSU beats USS on all three paired seeds, and the
  interval excludes 0. Diamond shows no consistent direction.
- **After tuning.** The SSU − USS gap after each screen:

| SSU − USS after tuning | California RMSE | Diamond RMSE | Churn accuracy (pp) |
| --- | --- | --- | --- |
| After learning-rate screen | −0.01085 [−0.02790, +0.00620] | +0.00067 [−0.00285, +0.00420] | +0.250 [−0.646, +1.146] |
| After regularization screen | −0.01828 [−0.02757, −0.00900] | not scheduled | +0.233 [−0.451, +0.917] |

- **California** still favours SSU after the regularization screen. After the learning-rate
  screen, however, its interval crosses 0.
- **Churn**'s advantage shrinks after tuning, and both of its intervals cross 0.
- **Diamond**'s learning-rate screen picked the original setting, so that row reuses the
  fixed-setting runs. It is not an independent repeat.

### All eight masks (fixed setting, test)

| Mask | California RMSE | Diamond RMSE | Churn accuracy |
| --- | --- | --- | --- |
| SSS | 0.45425 ± 0.00252 | 0.13763 ± 0.00073 | 85.98% ± 0.03 |
| SSU | 0.45479 ± 0.00051 | 0.13700 ± 0.00069 | 86.13% ± 0.13 |
| SUS | 0.46011 ± 0.00166 | 0.13500 ± 0.00087 | 85.95% ± 0.09 |
| USS | 0.47107 ± 0.00240 | 0.13632 ± 0.00081 | 85.47% ± 0.08 |
| SUU | 0.46433 ± 0.00296 | 0.13548 ± 0.00082 | 85.93% ± 0.10 |
| USU | 0.47162 ± 0.00138 | 0.13679 ± 0.00102 | 85.58% ± 0.08 |
| UUS | 0.46986 ± 0.00077 | 0.13553 ± 0.00116 | 85.50% ± 0.22 |
| UUU | 0.46799 ± 0.00056 | 0.13671 ± 0.00091 | 85.07% ± 0.71 |

![Figure A: test score of every mask in the fixed setting; dots are seeds](reports/full/figures/A_positions.png)

The following are descriptive observations, not pre-registered tests:
- **California and Churn.** Every mask with **U in layer 2** (USS, USU, UUS, UUU) is worse
  than every mask with S there.
- **More parameters.** The fully unshared UUU has about 21× the parameters of SSS, yet it is
  worse than SSS on both of these datasets.
- **Diamond.** The masks differ by only about 2% and show no clear pattern.

### Error decomposition (California)

The ensemble MSE splits exactly into the mean member MSE minus the members' disagreement D:

| | Mean member MSE | Disagreement D | Ensemble MSE |
| --- | --- | --- | --- |
| SSU | 0.21535 | 0.00851 | 0.20684 |
| USS | 0.23250 | 0.01059 | 0.22191 |

SSU has *lower* member error and also *less* diversity. So its advantage does not come from
more diverse members. The decomposition is an identity: it describes the result but does not
prove a cause.

### Reproduction of the official models

Mean of 3 seeds on our CPU:

| Dataset / metric | MLP | TabM | TabM-packed |
| --- | --- | --- | --- |
| California RMSE | 0.49869 | 0.44201 | 0.47664 |
| Diamond RMSE | 0.14219 | 0.13048 | 0.13529 |
| Churn accuracy | 85.23% | 86.00% | 85.83% |

The official configs use their own depth and width, which differ from our controlled
4 × 256 setting. So numbers cannot be compared across the two tables, and "SSU beats USS"
does not mean "SSU beats official TabM". We ran FP32 on a CPU, not BF16 on an A100 as in the
paper, so this is not a same-hardware reproduction.

### Limits

- **Few seeds.** Each comparison uses only 3 training seeds on one fixed data split, so the
  intervals describe training randomness only.
- **No multiple-comparison correction** was applied.
- **Crossing 0 is not equivalence.** An interval that crosses 0 does not show that the two
  masks are equal.
- **No general claim.** These results do not support a general claim that SSU beats USS.

## Files

| File | Contents |
| --- | --- |
| [model.py](model.py) | `SharingLinear` (the shared/unshared layer), the 8 masks, building models from the official initialization, parameter groups |
| [train.py](train.py) | Preprocessing, one training step, `evaluate`, `fit` (early stopping, checkpoints), prediction export |
| [experiment.py](experiment.py) | Entry point: expand the plan, train, select on validation, freeze, then test |
| [analysis.py](analysis.py) | Metrics, paired statistics, summary tables, the three figures, the evidence bundle |
| [test_study.py](test_study.py) | 62 tests: layer math, preprocessing, resume, old-artifact compatibility, a full small pipeline |
| [config.yaml](config.yaml) | Everyday settings: datasets, k, width, seeds, learning-rate factors, regularization candidates |
| [requirements.txt](requirements.txt) | Exact versions of all 67 packages (Python 3.10.19) |

To read the method, start with `SharingLinear` in `model.py`, then `training_step` and `fit`
in `train.py`.

```
tabm-sharing-study/
├── tabm/                       # official TabM code (git submodule, commit 28e47ae)
├── reports/full/               # formal results: analysis/ (8 tables), figures/ (A, B, C),
│                               #   frozen selections, test-access log, evidence_bundle.zip
├── data/                       # the 3 datasets; downloaded, not in the repository
└── artifacts/                  # written by runs; not in the repository
    ├── full_runs/<run_id>/     # one folder per training: best.pt, last.pt,
    │                           #   train_log.jsonl, predictions_*.npz, metrics_*.json, ...
    ├── initialization/<data>/  # starting weights per seed, shared by all masks
    └── preprocessing/<data>/   # preprocessors fitted on the train split
```

## How to run

Get the code together with the official TabM submodule, then run every later command from
the repository root:

```bash
git clone --recurse-submodules https://github.com/Liuzycn/tabm-sharing-study.git
cd tabm-sharing-study
```

If you cloned without `--recurse-submodules`, run `git submodule update --init` once.

Create the environment (needs internet):

```bash
/usr/bin/python3 -m venv /tmp/uvtool && /tmp/uvtool/bin/pip install "uv==0.9.7"
/tmp/uvtool/bin/uv python install 3.10.19 --no-bin
/tmp/uvtool/bin/uv venv --python 3.10.19 .venv
/tmp/uvtool/bin/uv pip install --python .venv/bin/python -r requirements.txt
```

Download the data:

```bash
mkdir -p local data
curl -L https://huggingface.co/datasets/rototoHF/tabm-data/resolve/main/data.tar -o local/tabm-data.tar
tar -xf local/tabm-data.tar -C data california diamond churn
```

- **What gets downloaded.** The archive is the TabM benchmark data, about 1 GB covering all
  of its datasets. The `tar` command extracts only the three used here.
- **Clean-up.** You can delete `local/` afterwards.

Look at the plan and the existing results without training:

```bash
.venv/bin/python experiment.py plan     # the 253-job plan
.venv/bin/python analysis.py            # fixed-setting test means from reports/full
```

Train one model, from training through freezing to the final test:

```bash
.venv/bin/python experiment.py run --dataset california --mask SSU --seed 0 --output reports/example_run
```

Run the full study again, or continue it after an interruption:

```bash
.venv/bin/python experiment.py run --output reports/run_v2
.venv/bin/python experiment.py run --output reports/run_v2 --resume
```

- **New folder.** A new run needs a new or empty output folder, and `reports/full/` is never
  overwritten.
- **Resume.** `--resume` restarts from the last finished epoch. It stops if any input file
  has changed.
- **Old run.** The formal run was made with older code, so it cannot be resumed with the
  current code.
- **Hardware.** The pipeline runs on CPU only.

Tests and lint:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest test_study.py -q -p no:cacheprovider
.venv/bin/ruff format --check --no-cache --config tabm/pyproject.toml *.py
.venv/bin/ruff check --no-cache --config tabm/pyproject.toml *.py
```

- **Lint.** Formatting and lint use the official TabM repository's own ruff settings.
- **Skipped tests.** Three tests read preprocessors saved by the formal run. Without those
  local files they are skipped, so a fresh clone reports 59 passed, 3 skipped.

## History

| Date | Change |
| --- | --- |
| 2026-10-28 | The original multi-folder package was reduced to the five files above |
| 2026-12-05 | Duplicate code merged, long functions split, unused GPU branches removed; outputs and run_ids checked identical |
| 2026-12-07 | `NOTICE` folded into this README; `pyproject.toml` and `uv.lock` replaced by `requirements.txt` |
| 2026-12-09 | Code formatted and linted with the TabM repository's ruff settings; moved into its own repository with TabM as a submodule; analysis outputs checked identical |

## Attribution and license

- **TabM code.** Built on the official TabM code, <https://github.com/yandex-research/tabm>,
  commit `28e47ae301c92ec37787dde1ce923a0793f405b4`, by Yury Gorishniy and the TabM authors.
  It is licensed under the Apache License 2.0; the full text is in
  [tabm/LICENSE](https://github.com/yandex-research/tabm/blob/28e47ae301c92ec37787dde1ce923a0793f405b4/LICENSE).
- **What we adapted.**
  - `model.py` follows the layer equation and initialization in `paper/lib/deep.py`.
  - `train.py` keeps the preprocessing of `paper/lib/data.py` and the paper's protocol:
    per-member loss with validation on the ensemble.
- **Code we did not copy.** No code was copied from Google Uncertainty Baselines or
  TorchUncertainty. We only reviewed them for design ideas and known issues.
- **Research tool.** Agent Reach (MIT license) was a separate research tool used during
  design. It is neither part of this repository nor a dependency.
- **Datasets.** The benchmark data mirror grants no rights beyond each original dataset's
  license. Checking where each dataset's license comes from is still an open item.
