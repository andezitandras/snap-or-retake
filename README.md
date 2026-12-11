# Snap or Retake: my solution

**The selected submission** (step 11 in [`EXPERIMENTS.md`](EXPERIMENTS.md)) is an ensemble of four
ImageNet-pretrained ConvNeXt regressors. Each one was trained as four fold models on the
`group_strict` folds, so 16 checkpoints in all:

| model | weights | input | test-time views | trained on |
|---|---|---|---|---|
| ConvNeXt-Tiny (`configs/convnext_tiny.yaml`) | torchvision, ImageNet-1k | 768 px | 2 (as is, mirrored) | RTX 3050 Laptop, bfloat16 |
| ConvNeXt-Tiny (`configs/convnext_tiny_1024.yaml`) | torchvision, ImageNet-1k | 1024 px | 4 (plus upside down, both) | Kaggle 2× T4, float16 |
| ConvNeXt V2-Base (`configs/convnextv2_base_768.yaml`) | timm, FCMAE + ImageNet-22k | 768 px | 4 | Kaggle 2× T4, float16 |
| ConvNeXt V2-Tiny (`configs/convnextv2_tiny_1024.yaml`) | timm, FCMAE + ImageNet-22k | 1024 px | 4 | Kaggle 2× T4, float16 |

The 16 predictions for a photograph are averaged with equal weights:
- **out-of-fold RMSE:** 0.1098, against the reference's 0.1958;
- **public RMSE:** 0.12153 (step 8's was 0.12867).

Every step from the reference to this, with each one's numbers, is in `EXPERIMENTS.md`. The rest
of this README, from [The reference solution](#the-reference-solution) on, is the reference's own
guide, and still how this repository is set up and run.

**What each prediction is a function of:** the photograph alone, and our own trained weights.
- Each test photograph is resized, letterboxed and standardised on its own, with the pixel
  statistics of the training photographs stored in the checkpoint. The networks run in evaluation
  mode and normalise per image (LayerNorm).
- The only test-time augmentation is flipped copies of the same photograph.
- Prediction makes no network access. The checkpoints rebuild every network with
  `pretrained=False`; this was checked in a container without network and with empty weight caches.
- No metadata, OCR or other test photographs are used.
- The pretrained ImageNet weights are downloaded only for training.

## Reproduce the selected submission

1. **Set up** Docker and the data as in [Set it up](#set-it-up) and [The data](#the-data), then resize
   the photographs once:
   ```bash
   docker compose build
   docker compose run --rm dev python -m src.prepare
   ```
2. **Download the checkpoints:** `snap-or-retake-checkpoints.tar`, **2,740,664,320 bytes (2.55 GiB)**,
   SHA-256 `c70a218c1b358a0f5576aea6bdabae3bcc01088632a9c1a210433ffb2db02680`, from
   **https://drive.google.com/file/d/1lwGfongFdIgEm9mTOB25i-m77hQaRdLk/view?usp=sharing**.
   Unpack it in the repository root; it holds the 16 `.pt` files under their `models/...` paths:
   ```bash
   sha256sum snap-or-retake-checkpoints.tar        # must print the checksum above
   tar -xf snap-or-retake-checkpoints.tar          # Windows 10/11 has tar too
   ```
3. **Predict and check.** Each checkpoint uses the views of its own config, and the `@2` overrides
   that for the 768 px ConvNeXt-Tiny (step 7):
   ```bash
   docker compose run --rm dev python -m src.predict \
       models/convnext_tiny/convnext_tiny_768_fold{0,1,2,3}_seed42.pt@2 \
       models/convnext_tiny_1024/convnext_tiny_1024_fold{0,1,2,3}_seed42.pt \
       models/convnextv2_base_768/convnextv2_base_768_fold{0,1,2,3}_seed42.pt \
       models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold{0,1,2,3}_seed42.pt \
       --batch-size 4 --out submissions/ensemble_e4.csv
   docker compose run --rm dev python scripts/check_submission.py submissions/ensemble_e4.csv
   ```
   On a 4 GB laptop GPU (RTX 3050, bfloat16) this took 2 h 10 min. Another GPU, or float16
   instead of bfloat16, moves single predictions by up to about 0.003, and by 0.0003 on average.

The individual checkpoints' SHA-256 checksums, for `sha256sum -c` from the repository root:

```
7c391684cf776db42793bb29b79350df1c3337c07638cb361f2b3ce9ef2cfaa8  models/convnext_tiny/convnext_tiny_768_fold0_seed42.pt
ad6ead6b72fac7052750ba570233e8324f2fe3315d15911a963e94d4ad1eec83  models/convnext_tiny/convnext_tiny_768_fold1_seed42.pt
47d4e1b8e14a41770a4d06513cca366603c6a24dd255b3bd25f3e0d74c037521  models/convnext_tiny/convnext_tiny_768_fold2_seed42.pt
4e0fa005a960ff8879df7681930008ac36003ec019dcae2cb74f6a844075c2f1  models/convnext_tiny/convnext_tiny_768_fold3_seed42.pt
a2b5383bfd61c1c3e0c2d60de36b4d1b89b7df6c8cf80754b440a2e0dea91621  models/convnext_tiny_1024/convnext_tiny_1024_fold0_seed42.pt
a6b0f244dbf3a848d0c6cce02b3e2f7bd352cca850e24d2af7450bc37e64b026  models/convnext_tiny_1024/convnext_tiny_1024_fold1_seed42.pt
846082eff5645bdcd3736fb47ef674fdbf4e0b16c33c54a76de0d6da3d9fcf78  models/convnext_tiny_1024/convnext_tiny_1024_fold2_seed42.pt
f1deba9d0d3c14426cf81e06f6b3593ab633862dc620a85c806c94eea1c5e7c7  models/convnext_tiny_1024/convnext_tiny_1024_fold3_seed42.pt
7fe73e34fbd9a744266ae0f2b6533a497c323b6eede6aa856a1f4307ba7d6a8c  models/convnextv2_base_768/convnextv2_base_768_fold0_seed42.pt
5ff0d2d6be892345b5fb6d432f36dd402a3ca2f53b368c69b981675103c1f6bf  models/convnextv2_base_768/convnextv2_base_768_fold1_seed42.pt
dbed43a8d5d233c6b7e3a5178254a0a6d9b98e051eb34c6da40ea03a6849f36c  models/convnextv2_base_768/convnextv2_base_768_fold2_seed42.pt
738e50ba018b6e0281c285e15389222bd9885dd13007f5b4efce3a4f95faf13f  models/convnextv2_base_768/convnextv2_base_768_fold3_seed42.pt
c3ad32d8727770cab8e9b7665ffa1a59838b7d54a3c4e5b865985cc4675e3f02  models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold0_seed42.pt
433a0015d9e983ad6c278b0090e14c9e300a6a6ce612e0fa53cedbdf1d88b4e0  models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold1_seed42.pt
c93313bc16974ab468c576a8ed0926ddb2b0d1aa5205f8ef1031ec69d65c271e  models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold2_seed42.pt
c21d211893844daa0fabcbbc60d43059108d41dff6d6c29d1dfa7d5e90091562  models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold3_seed42.pt
```

## Retrain every step

Each command runs inside the container (`docker compose run --rm dev ...`) or in a Kaggle
notebook, from the repository root. `scripts/run_folds.sh CONFIG OUT` runs the checks
(`scripts/sanity.py`), the four fold runs and the out-of-fold RMSE. `scripts/kaggle_run.sh CONFIG
OUT SUBMISSION` does the same on Kaggle's two T4s, with folds 0-1 and 2-3 running in parallel,
and then writes that model's own submission.

| step | command | where it ran |
|---|---|---|
| 0 | `bash scripts/run_folds.sh configs/reference.yaml models/reference` | laptop |
| 1 | `bash scripts/run_folds.sh configs/lr1e-3.yaml models/lr1e-3` | laptop |
| 2 | `bash scripts/run_folds.sh configs/resnet18.yaml models/resnet18` | laptop |
| 3 | `bash scripts/run_folds.sh configs/resnet18_1024.yaml models/resnet18_1024` | laptop |
| 4 | `bash scripts/run_folds.sh configs/convnext_tiny.yaml models/convnext_tiny` | laptop, 2.3 h |
| 5, 6 | `bash scripts/kaggle_run.sh configs/convnext_tiny_1024.yaml models/convnext_tiny_1024 submissions/convnext_tiny_1024.csv`: step 5 is `*_val_tta1.csv`, step 6 is `*_val.csv` | Kaggle, 1.4 h |
| 7 | `python scripts/rescore.py models/convnext_tiny models/convnext_tiny_tta2 --tta 2` then `python scripts/oof.py models/convnext_tiny_tta2` | laptop |
| 8 | `python scripts/blend.py models/ensemble_768tta2_1024tta4 models/convnext_tiny_tta2 models/convnext_tiny_1024` then `python scripts/oof.py models/ensemble_768tta2_1024tta4` | laptop, seconds |
| 9 | `bash scripts/kaggle_run.sh configs/convnextv2_tiny_1024.yaml models/convnextv2_tiny_1024 submissions/convnextv2_tiny_1024.csv` | Kaggle, 2.8 h |
| 10 | `bash scripts/kaggle_run.sh configs/convnextv2_base_768.yaml models/convnextv2_base_768 submissions/convnextv2_base_768.csv` | Kaggle, 3.5 h |
| 11 | `python scripts/blend.py models/ensemble_e4 models/convnext_tiny_tta2 models/convnext_tiny_1024 models/convnextv2_base_768 models/convnextv2_tiny_1024` then `python scripts/oof.py models/ensemble_e4`; the submission as above | laptop |

**The Kaggle runs** used a private notebook with *GPU T4 x2* and *Internet* on (for `git clone` and
the pretrained weights). It had the competition and the training dataset as inputs, and
`GITHUB_TOKEN` and `WANDB_API_KEY` as Secrets. The notebook:
1. clones this repository;
2. links `data/raw` to the inputs as in [Without a GPU of your own](#without-a-gpu-of-your-own);
3. runs `python -m src.prepare`;
4. runs the `kaggle_run.sh` command(s) above.

`kaggle_run.sh` installs the timm, huggingface_hub and safetensors versions pinned in
`requirements.txt` if Kaggle's differ.

Every number is seed 42. A rerun on another GPU, or in another precision, moves a fold's RMSE by
about a thousandth.

# The reference solution

This is the model behind the **Reference solution** line on the leaderboard of
the **Snap or Retake: Document Photo Usability** competition, and a repository
you can start the competition from. It is lab 4's network with a setting from
lab 4 that works well enough, trained on all the training photographs: a small
convolutional network of 25 thousand weights, trained from scratch on grey
768 × 768 px pages. About four hundred lines of Python.

**Using it is a suggestion, not a requirement.** You may build on your lab
repositories, on the course template or on anything else you write. Whatever
you build on, the reference is the starting point you are measured from: the
signature line below is defined by its score, and the first row of your
experiment log is the reference, scored on the same four folds as everything
after it (`assign_folds` in `src/data.py`).

For the signature you improve on the reference in at least four validated
steps, and your selected submission must reach a private RMSE at least 25 %
below the reference's, that is **0.157 or lower** (`practices/README.md`,
section 6).

| RMSE | 4-fold CV by `group_strict` | public leaderboard | private leaderboard |
|---|---|---|---|
| constant (the training mean, 0.748) | 0.230 | 0.280 | 0.275 |
| **this reference** | **0.194** | **0.216** | **0.210** |
| the signature line | | | 0.157 |

**The leaderboard numbers are higher than the cross-validation ones, for every
model.** The test pages are new layouts photographed with other phones in other
rooms, and their labels are more spread out: even the constant does worse
there. Compare your models with each other on the folds; the leaderboard tells
you where you stand, not which of two close variants is better.

One run takes about 2 minutes on an NVIDIA RTX 3500 Ada laptop GPU and about
20 minutes on **four laptop CPU cores**, so the reference itself needs no GPU.
What you build on it probably will (see [below](#without-a-gpu-of-your-own)).

## Set it up

This folder is lab 3's Docker environment plus the reference code. How you
keep it in git is up to you: a new repository of its own (the simplest, and
what the commands below do), or a separate branch of a repository you already
have. Whichever you choose, the repository you hand in must have **only your
solution on its `main` branch** ([What you hand in](#what-you-hand-in)).

```bash
git -C <course> pull                                           # Linux, macOS, Git Bash
cp -r <course>/reference_solution ~/snap-or-retake
cd ~/snap-or-retake
git init && git add . && git commit -m "reference solution"
```

```powershell
git -C <course> pull                                           # Windows PowerShell
Copy-Item -Recurse <course>\reference_solution $HOME\snap-or-retake
cd $HOME\snap-or-retake
git init; git add .; git commit -m "reference solution"
```

Commit it as it is before you change anything, so your own changes show up as
diffs against the reference. Push it to a **private** repository: rule 7 asks
for the code behind your submission.

**Docker**, as in lab 3:

```bash
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
docker compose build          # instant if lab 3's image is still there: same name, same content
docker compose run --rm dev python scripts/check_env.py
```

**On a machine with an NVIDIA GPU** the GPU has to be switched on, in one of
two ways (pick one):

* **once, in `.env`** (recommended): uncomment the `COMPOSE_FILE` line for your
  operating system. Every command in this README then uses the GPU as written;
* **or in every command**: leave `.env` alone and put
  `-f docker-compose.yml -f docker-compose.gpu.yml` after `docker compose`, for
  example
  `docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm dev python scripts/check_env.py`.

Either way, `check_env.py` then prints a `gpu` line with the card's name; if it
says `not available`, the run is on the CPU.

**Weights & Biases**, as in labs 3 and 4: every training run logs to it
([below](#weights--biases)). Paste your key from https://wandb.ai/authorize
into `.env` after `WANDB_API_KEY=` now; your lab-3 `.env` has it already.

## The data

Two downloads, from two places. `data/raw/` in this repository is empty
(only a `.gitkeep`): you put the files there yourself, and nothing in `data/`
goes into git.

| what | where it comes from |
|---|---|
| `train.csv`, `train/` (1841 .jpg) | **the training dataset released earlier**, the one you used in the labs. Copy both from your lab repository's `data/raw/`, or download the dataset again: its link is in the competition's *Data* description |
| `test/` (1628 .jpg), `sample_submission.csv` | **the competition**: its *Data* tab, *Download All* |

Unpack them so that exactly these four exist:

```
data/raw/train.csv                the labels and the grouping columns
data/raw/train/                   1841 training photographs
data/raw/test/                    1628 test photographs
data/raw/sample_submission.csv    the image_id of every test photograph
```

## Run it

Three commands, from the repository root:

```bash
docker compose run --rm dev python -m src.prepare                   # resize once, ~3 min
docker compose run --rm dev python -m src.train --fold all          # train on every photograph
docker compose run --rm dev python -m src.predict models/reference/smallcnn_768_foldall_seed42.pt
```

The last one writes `submissions/reference.csv`. Check it before you upload
it:

```bash
docker compose run --rm dev python scripts/check_submission.py submissions/reference.csv
```

Its score will be close to the reference line but probably not equal to it:
another seed moves the private score anywhere between 0.204 and 0.216, and
another GPU or a CPU does the arithmetic in a slightly different order.

## Validate on the folds

**Why not just use the leaderboard.** Kaggle scores every upload on all test
photographs but shows you only part of the result. The **public leaderboard**
is the RMSE on about a third of the test pages, shown right after each upload.
The **private leaderboard** is the RMSE on the other two thirds; it stays
hidden until the deadline, and it alone decides the ranking and the signature
line. A third of the pages is a handful of sheets, so two versions of a model
that differ by a few thousandths on the public board are often in the opposite
order on the private one. Worse, every choice you make by looking at the public
score fits those few pages a little more: after a few weeks of tuning on it,
the public score flatters you and the private one, revealed at the end, does
not. With five uploads a day you also cannot test much there. The folds have
none of these problems: they are yours, as many runs as you like, and the
photographs they hold out never shaped the model.

Train on three folds and score the fourth:

```bash
docker compose run --rm dev python -m src.train --fold 0             # folds 1-3 train, fold 0 validates
```

It prints the validation RMSE after every epoch and writes the predictions to
`models/reference/*_val.csv`. Run all four (`--fold 0`, `1`, `2`, `3`); the
number to compare is the RMSE of the four validation files pooled together,
the out-of-fold RMSE, which is 0.194 for the reference. The fold split is by
`group_strict` (lab 3): the six strict units of the training set are dealt
into 4 folds of 370 to 560 photographs, and no page or layout is on both
sides.

Everything that changes the result is in `configs/reference.yaml`. To try
something, copy it (`cp configs/reference.yaml configs/my_try.yaml`), change
the copy, and pass `--config configs/my_try.yaml` to `train`. Keep every
config you submitted from; rule 7 asks you to reproduce the submission.

## Before a long run: the checks

Whenever you change the network, the loss or the input, run lab 4's checks
before you spend an hour of training on the change:

```bash
docker compose run --rm dev python scripts/sanity.py --config configs/my_try.yaml
```

They take seconds on a GPU and a minute or two on a CPU, and each prints PASS
or FAIL:

1. **one forward pass**: one finite number per photograph, a prediction in [0, 1];
2. **the loss before training**: about the loss of predicting the training
   mean, because the output bias starts there;
3. **overfit one batch**: trained on 16 photographs only, the loss falls below
   0.001. If it cannot, there is a bug, and more data will not fix it;
4. **the same seed twice**: two short runs from one seed give the same losses,
   or no two of your runs can be compared.

The checks use the network (`src/model.py`), the image size of the config, and
the loss with its prediction (`src/loss.py`), the same ones `train.py` and
`predict.py` use. A failed check exits with an error, so
`python scripts/sanity.py --config ... && python -m src.train ...` never starts
a run that cannot learn.

## Weights & Biases

Every run of `src.train` logs its config, its curves (training and validation
RMSE, learning rate, per epoch) and its final validation RMSE to the W&B
project `snap-or-retake`. The four fold runs of one experiment share a group
named after their `--out` folder, so `models/lr1e-3` shows up as the group
`lr1e-3`. `EXPERIMENTS.md` stays the record you hand in; W&B is where you
compare curves and look up what a run did.

`WANDB_MODE` in `.env` decides where the logs go: `online` (the default),
`offline` (into `wandb/`, uploaded later with `wandb sync wandb/offline-run-*`),
or `disabled`. Without a key the run is logged anonymously, with a link you can
claim later; without a network it falls back to offline. Logging never changes
a result: the run starts before the seed is set.

## What is in it, and why

| file | what |
|---|---|
| `configs/reference.yaml` | data paths, image size, the network's widths, the training schedule |
| `src/config.py` | reads the config; the seed, the device, mixed precision |
| `src/data.py` | the tables, the folds, the resize, the letterbox, the augmentation: everything that touches pixels |
| `src/model.py` | the network, and loading it back from a checkpoint |
| `src/loss.py` | the loss, and how the network's output becomes a prediction: change the two together |
| `src/optim.py` | the parameter groups and the learning-rate schedule |
| `src/evaluate.py` | predictions for a set of photographs, and the RMSE |
| `src/prepare.py` | resizes every photograph once to 1024 px on the long side |
| `src/train.py` | one training run, on three folds or on all of them: puts the pieces above together |
| `src/predict.py` | one or more checkpoints in, a submission out |
| `src/tracking.py` | the Weights & Biases logging of `train.py` |
| `scripts/sanity.py` | the checks before training (lab 4) |
| `scripts/check_submission.py` | checks a submission file before you upload it |
| `scripts/check_env.py` | checks the container, as in lab 3 |
| `EXPERIMENTS.md` | the template of your experiment log |
| `Dockerfile`, `docker-compose*.yml`, `requirements.txt` | lab 3's environment, unchanged |

The choices, and the lab each one comes from:

* **Validation by `group_strict`** (lab 3). A random split would put
  photographs of the same page on both sides and flatter the score by a fifth.
* **Grey pages at 768 px through a 7 × 7 stride-4 stem** (lab 4). The label is
  mostly about fine blur; at 256 px it is gone. The stem reads every pixel
  and hands a 192 px map to the rest of the network. The resize uses area
  averaging for the same reason.
* **Conv-BatchNorm-ReLU blocks, average and maximum pooling side by side**
  (lab 4). The average says how sharp the page is overall, the maximum how
  bad its worst region is.
* **He initialisation, the output bias at the training mean** (lecture 4,
  lab 4). The network returns a logit; the sigmoid is applied in the loss and
  in `predict`.
* **AdamW with weight decay on the weights only, warm-up then cosine, gradient
  clipping, 12 epochs, the last epoch kept** (lecture 5, lab 4). The number of
  epochs is fixed in advance, so the `all` run needs no validation set and a
  fold run measures exactly what the `all` run does.
* **Mirror and shift only** (lab 4). Brightness and blur are what the label
  measures; augmenting them trains the network on wrong labels.
* **MSE loss**, because the metric is RMSE.

## Where to go from here

The reference is where lab 4 ended. None of the techniques that came after it
in the lectures and the labs is in it, and much of that matters on this data. Which parts,
and how much, is what your experiments are for. Code from your lab
repositories may be brought over, as long as it ends up as part of your
solution.

Two habits make the difference between four steps and four guesses:

* **One change at a time, four folds each.** A change that does not lower the
  out-of-fold RMSE does not help, however reasonable it sounds. Small
  differences on a single fold are noise.
* **Look at the errors.** The `*_val.csv` files have `family`. Where is the
  model worst, and why?

## The experiment log

The signature asks for at least four changes, each of which lowered the
out-of-fold RMSE compared with the step before it. Record them in
`EXPERIMENTS.md` at the root of this repository, as you go, not on the
deadline. Changes that did not help belong in it too; they just do not count
towards the four.

## What you hand in

The full rules are in `practices/README.md`, section 5. In short, four things:

1. **Kaggle predictions**, uploaded to the competition, with your final
   submission selected on *My Submissions*.
2. **A git repository whose `main` branch is your solution and nothing else**,
   runnable by someone else from its README:
   * the code that produced the selected submission, and the commands that
     run it;
   * the config of every step in your experiment log, so that each number in
     it can be reproduced;
   * `EXPERIMENTS.md` (item 4) and a README.

   Not on `main`: lab code, notebooks of abandoned ideas, copies of other
   pipelines, anything the submission does not use. Keep those on another
   branch or in another repository. A commit history that shows the work is
   welcome on `main`; dead code in its final state is not.
3. **The trained checkpoint behind your selected submission**: committed if it
   is small enough, otherwise a download link in the README with the file's
   size and SHA-256 checksum.
4. **The experiment log**, `EXPERIMENTS.md`: one table, from the reference to
   your selected submission.

## Without a GPU of your own

**Kaggle Notebooks** give a free weekly GPU quota (*Settings → Accelerator →
GPU*; your phone number has to be verified). Kaggle sets the number of hours
itself: it is 30 a week as this is written, shown under the accelerator in
*Session options*. In a new notebook, add the competition and
the training dataset as inputs (*Add Input*), switch *Internet* on (for
`git clone`, W&B and any pretrained weights), add your W&B key as a Kaggle
*Secret* named `WANDB_API_KEY`, then:

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")   # or WANDB_MODE=disabled
os.environ["PYTHONPATH"] = "."          # what the Docker image sets: scripts/sanity.py imports src
!git clone https://<token>@github.com/<you>/snap-or-retake.git repo
%cd repo
!ln -s /kaggle/input/<training-dataset>/train data/raw/train
!cp /kaggle/input/<training-dataset>/train.csv data/raw/
!ln -s /kaggle/input/<competition>/test data/raw/test
!cp /kaggle/input/<competition>/sample_submission.csv data/raw/
!python -m src.prepare && python -m src.train --fold all
!python -m src.predict models/reference/smallcnn_768_foldall_seed42.pt
```

Look up the two `/kaggle/input/...` folder names in the notebook's input panel.
A private repository needs a GitHub token with read access in the URL (add it
as a Kaggle *Secret*, never in the notebook's text). Download the checkpoint
and the submission from the *Output* panel and commit the config you trained
with; the checkpoint goes where [What you hand in](#what-you-hand-in) says.
**Colab** works the same way with the data copied to a private Google Drive.
Either way the photographs stay private: never a public notebook, never a
public link.
