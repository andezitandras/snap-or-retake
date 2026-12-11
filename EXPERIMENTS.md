# Experiment log

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

Every number below is the validation RMSE on the `eval_ok` rows of one fold,
and the out-of-fold RMSE pools all 1794 of them (`python scripts/oof.py models/<name>`).
Seed 42 throughout.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, my own run | the starting point (README: 0.194) | `configs/reference.yaml` | 0.1788 | 0.1821 | 0.2336 | 0.1745 | 0.1958 | yes |
| 1 | learning rate 2e-3 → 1e-3 (on 0) | the reference's validation RMSE jumps between epochs; a smaller step should settle better | `configs/lr1e-3.yaml` | 0.1791 | 0.1890 | 0.2340 | 0.1821 | 0.1993 | no |
| 2 | lab 4's SmallCNN → ImageNet-pretrained ResNet18 (on 0), conv1 summed to one grey channel; lr 3e-4 with the head at 10×, batch 16 | the reference underfits: train RMSE ≈ val RMSE and the predictions are pulled to the mean (step 1's errors). Pretrained edge and texture filters should read blur far better than 25k weights learnt from 1.4k photos | `configs/resnet18.yaml` | 0.1342 | 0.1413 | 0.1702 | 0.1353 | 0.1472 | yes |
| 3 | 768 → 1024 px (on 2); batches of 8, two summed per optimiser step | 1381 of the 1794 scored pages are set in 7–9.5 pt; shrunk 2.7× from 2048 px to 768 px, those letters are a few pixels tall, and the blur that ruins OCR goes with them. 1024 px is the resize cache itself, so nothing is resized | `configs/resnet18_1024.yaml` | 0.1378 | 0.1468 | 0.3227 | 0.1473 | 0.2128 | no |
| 4 | ResNet18 → ImageNet-pretrained ConvNeXt-Tiny (on 2); batches of 4, four summed per step; lr 1e-4, head 10× | a stronger pretrained network; ConvNeXt normalises each photograph on its own (LayerNorm), so the batch of 4 that a 4 GB GPU allows does not hurt it the way small batches most likely hurt BatchNorm in step 3 | `configs/convnext_tiny.yaml` | 0.1268 | 0.1103 | 0.1171 | 0.1048 | 0.1144 | yes |
| 5 | 768 → 1024 px, stochastic depth 0.1 → 0.3, 180° rotations added (on 4); **Kaggle T4, float16** | 1024 px: three pages in four are set in 7–9.5 pt, and the shrink to 768 px leaves those letters a few pixels tall; ConvNeXt's LayerNorm does not mind the small batch that broke step 3. Regularisation: step 4 fits its training photographs far closer than it generalises (0.046 against 0.114) | `configs/convnext_tiny_1024.yaml` (`*_val_tta1.csv`) | 0.1228 | 0.1188 | 0.1129 | 0.1136 | 0.1164 | no |
| 6 | flip TTA, 4 views (on 5, not kept; recorded, not counted) | averaging four lossless views of each photograph removes some of the noise of a single prediction | `configs/convnext_tiny_1024.yaml` (`*_val.csv`) | 0.1231 | 0.1169 | 0.1109 | 0.1121 | 0.1150 | no |
| 7 | flip TTA, 2 views (as is, mirrored) on step 4's models (on 4) | averaging two lossless views removes some of the noise of a single prediction; 2, not 4, because step 4 trained with the mirror but never upside down | `configs/convnext_tiny.yaml` + `scripts/rescore.py models/convnext_tiny models/convnext_tiny_tta2 --tta 2` | 0.1262 | 0.1091 | 0.1158 | 0.1033 | 0.1132 | yes |
| 8 | ensemble (on 7): step 7's models and step 6's 1024 px models (4 views), equal weights | the 768 px and 1024 px models make partly different errors (correlation 0.89), so their average beats either | `scripts/blend.py models/ensemble_768tta2_1024tta4 models/convnext_tiny_tta2 models/convnext_tiny_1024` | 0.1219 | 0.1101 | 0.1097 | 0.1055 | 0.1112 | yes |
| 9 | torchvision's ConvNeXt-Tiny weights (ImageNet-1k) → ConvNeXt V2-Tiny's (timm: masked-image pretraining, ImageNet-22k, ImageNet-1k at 384 px) (on 6, nothing else changed); **Kaggle T4, float16** | the architecture switch was the largest gain so far (step 4); these weights score 85.1 % against 82.5 % on ImageNet at the same size, saw 14 M images rather than 1.3 M, and the masked-image pretraining learns the fine local texture that blur is | `configs/convnextv2_tiny_1024.yaml` | 0.1216 | 0.1088 | 0.1205 | 0.1153 | 0.1171 | no |
| 10 | ConvNeXt V2-Base at 768 px (on 7): 89 M weights, the pretraining of 9; body lr 5e-5, stochastic depth 0.3, 180° rotations, 4 views; **Kaggle T4, float16** | a larger network with the better pretraining, at the resolution that worked best (step 4) | `configs/convnextv2_base_768.yaml` | 0.1243 | 0.1199 | 0.1180 | 0.1049 | 0.1158 | no |
| 11 | ensemble (on 8): step 8's two models plus 9 and 10, equal weights | 9 and 10 are weaker alone but err differently from the torchvision models (residual correlation 0.83–0.88), so the average of four should beat the average of two | `scripts/blend.py models/ensemble_e4 models/convnext_tiny_tta2 models/convnext_tiny_1024 models/convnextv2_base_768 models/convnextv2_tiny_1024` | 0.1181 | 0.1090 | 0.1091 | 0.1049 | 0.1098 | yes |

**Notes per step**

* **0, reference.** 0.1958 against the README's 0.194: another GPU (RTX 3050
  Laptop) adds up in another order. Fold 2 (strict units 1 and 8) is by far
  the hardest, at 0.234.
* **1, lr 1e-3.** Worse than the reference, 0.1993 against 0.1958: a tie on
  folds 0 and 2, worse on fold 1 (+0.007) and fold 3 (+0.008). The predictions are squeezed toward the mean: labels below 0.2 are
  over-predicted by +0.37 on average, labels above 0.9 under-predicted by −0.14.
  By family, `sparse` is worst (0.282, bias −0.065) and `table` is
  over-predicted (+0.055). A learning rate does not fix a model that is too
  weak, so the next step goes after capacity.
* **2, pretrained ResNet18.** 0.1472 against 0.1958, better on every fold
  (fold 2, the hardest: 0.234 → 0.170). Train RMSE now ends near 0.11, so the
  network has the capacity the SmallCNN lacked. Every family improved, `sparse`
  the most (0.283 → 0.188), and the family biases are gone (`table` +0.052 →
  +0.004). Still pulled to the mean at the ends, though much less: labels
  below 0.2 are over-predicted by +0.19 (was +0.36), labels of 0.9 and above
  under-predicted by −0.08 (was −0.14). About 40 s per epoch on the RTX 3050.
* **3, 1024 px.** A batch of 16 at 1024 px needs all 4 GB of the GPU and spills
  into system memory (14× slower), so batches of 8 with two summed per step
  keep step 2's effective batch and schedule (`train.accum_steps`; with 1, the
  training loop is the reference's, checked: reference fold 0 gives 0.1788
  again). The overfit check (`sanity.py --n 8`) fails at its default lr of
  1e-3 with 8 photographs, at 768 px as well, and passes at the training lr
  of 3e-4 (loss 0.0396 → 0.00000).
  Worse on every fold, and fold 2 broke: its training RMSE fell smoothly to
  0.126, but its validation RMSE jumped from 0.204 to 0.365 at epoch 11, with
  the learning rate nearly zero. Its predictions went off (some at exactly 0,
  mean 0.655 against a label mean of 0.776, `prose` under-predicted by 0.17).
  Fold 0 had a similar jump at epoch 6 and recovered. Fine training error with
  a broken evaluation points at BatchNorm: in evaluation it uses running
  averages collected from batches of 8, which are noisy and need not fit a
  held-out unit. A guess, not yet tested. Not kept; step 4 builds on step 2.
* **4, ConvNeXt-Tiny.** 0.1144 against 0.1472, better on every fold, and fold 2
  is no longer the outlier (0.170 → 0.117). Its curves are smooth, with no
  late jumps. Every family improved, `prose` (0.154 → 0.102) and `twocol`
  (0.142 → 0.101) the most. Still pulled to the mean at the low end: labels
  below 0.6 are over-predicted by +0.09 to +0.17 and carry half the squared
  error with a quarter of the photographs. It fits its training photographs
  far closer than it generalises (train RMSE 0.046 against 0.114). About
  2 min per epoch, 2.3 h for the four folds, on the RTX 3050.
* **5, 1024 px + regularisation.** One Kaggle run (2× T4, float16, 72 min of
  training, `scripts/kaggle_run.sh`). Worse than step 4, 0.1164 against
  0.1144: better on folds 0 and 2, worse on 1 and 3. The regularisation
  worked as regularisation (train RMSE at the end 0.073 against 0.048) but
  the validation error did not follow. The resolution did not help where it
  was meant to: pages under 9 pt score 0.1221 against 0.1214 at 768 px; 9–10
  pt got worse (0.110 against 0.099), 10 pt and over better (0.111 against
  0.116). With two changes in one step it cannot say which one cost what, and
  a gap of 0.002 between two machines (float16 here, bfloat16 for step 4) is
  close to what the precision alone can move. Not kept.
* **6, flip TTA on step 5.** TTA itself works on a model trained with the
  four views: 1 view 0.1164, 2 views 0.1154, 4 views 0.1150, lower on three
  folds of four. But it sits on step 5, which was not kept, and is still
  above step 4, so it does not count. On step 4's own fold 0 (trained without
  180° rotations), 2 views gave 0.1262 against 0.1267 and 4 views 0.1284.
* **7, 2-view TTA on step 4.** No training: the four fold checkpoints of
  step 4 predict their validation photographs again, as they are and
  mirrored (`scripts/rescore.py`; with `--tta 1` it reproduces step 4's files
  exactly). Better on all four folds, 0.1132 against 0.1144.
* **8, ensemble.** No training: step 7 and step 6 averaged photograph by
  photograph, equal weights fixed before scoring (`scripts/blend.py`). Better
  on folds 0 and 2 (the two where step 5 beat step 4), slightly worse on 1
  and 3; 0.1112 against 0.1132. The submission averages all eight
  checkpoints, each with the views it was scored with:
  `python -m src.predict models/convnext_tiny/convnext_tiny_768_fold{0,1,2,3}_seed42.pt@2 models/convnext_tiny_1024/convnext_tiny_1024_fold{0,1,2,3}_seed42.pt --batch-size 8 --out submissions/ensemble_768tta2_1024tta4.csv`.
* **9, ConvNeXt V2-Tiny's weights.** Worse than step 6, the same recipe
  with torchvision's weights: 0.1171 against 0.1150. Better on folds 0 and 1,
  worse on 2 and 3. It fits its training photographs less closely (train RMSE
  at the end 0.083 against 0.073), and is far better on good pages
  (usability above 0.9: 0.065 against 0.072) but worse on poor ones (below
  0.6: 0.174 against 0.165). Not kept on its own. timm 1.0.11 needs a
  `huggingface_hub` from before 1.0, so both are pinned in `requirements.txt`
  and `scripts/kaggle_run.sh` installs the pins on Kaggle. About 280 s per
  epoch on a T4, against 143 s for torchvision's Tiny at the same size.
* **10, ConvNeXt V2-Base at 768 px.** Worse than step 7: 0.1158 against
  0.1132. Better only on fold 0. Like step 9, it is the best model so far on
  good pages (0.063 against step 7's 0.076) and worse on poor ones (0.168
  against 0.162). Batches of 2 with 8 summed per step, since 1 photograph
  took 4.1 GiB in float16. About 360 s per epoch, 3 h for the four folds on
  two T4s. Not kept on its own.
* **11, ensemble of four.** No training: steps 7, 6, 9 and 10 averaged with
  equal weights. Two ensembles were fixed before scoring, this one and 9 + 10
  alone (0.1129), and the better was taken. Better than step 8 on every fold,
  0.1098 against 0.1112, most of it on good pages (above 0.9: 0.066 against
  0.072), where 9 and 10 are strongest. The submission averages all sixteen
  checkpoints, each with the views it was scored with:
  `python -m src.predict models/convnext_tiny/convnext_tiny_768_fold{0,1,2,3}_seed42.pt@2 models/convnext_tiny_1024/convnext_tiny_1024_fold{0,1,2,3}_seed42.pt models/convnextv2_base_768/convnextv2_base_768_fold{0,1,2,3}_seed42.pt models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold{0,1,2,3}_seed42.pt --batch-size 4 --out submissions/ensemble_e4.csv`.

The improving steps: 2, 4, 7, 8, 11. Steps 8 and 11 are both ensembles and
count once together, so the four steps of the signature are 2, 4, 7 and 11.

**Selected submission:** step 11, `submissions/ensemble_e4.csv`, public RMSE
0.12153 (out-of-fold 0.1098). Checkpoints: the sixteen fold models below, in one
archive, `snap-or-retake-checkpoints.tar`, 2,740,664,320 bytes, SHA-256
`c70a218c1b358a0f5576aea6bdabae3bcc01088632a9c1a210433ffb2db02680`, at
https://drive.google.com/file/d/1lwGfongFdIgEm9mTOB25i-m77hQaRdLk/view?usp=sharing (how to use it: README, "Reproduce the selected submission").
Step 8 before it: `submissions/ensemble_768tta2_1024tta4.csv`, public RMSE
0.12867 (out-of-fold 0.1112), the first eight checkpoints below.

| checkpoint | SHA-256 |
|---|---|
| `models/convnext_tiny/convnext_tiny_768_fold0_seed42.pt` | `7c391684cf776db42793bb29b79350df1c3337c07638cb361f2b3ce9ef2cfaa8` |
| `models/convnext_tiny/convnext_tiny_768_fold1_seed42.pt` | `ad6ead6b72fac7052750ba570233e8324f2fe3315d15911a963e94d4ad1eec83` |
| `models/convnext_tiny/convnext_tiny_768_fold2_seed42.pt` | `47d4e1b8e14a41770a4d06513cca366603c6a24dd255b3bd25f3e0d74c037521` |
| `models/convnext_tiny/convnext_tiny_768_fold3_seed42.pt` | `4e0fa005a960ff8879df7681930008ac36003ec019dcae2cb74f6a844075c2f1` |
| `models/convnext_tiny_1024/convnext_tiny_1024_fold0_seed42.pt` | `a2b5383bfd61c1c3e0c2d60de36b4d1b89b7df6c8cf80754b440a2e0dea91621` |
| `models/convnext_tiny_1024/convnext_tiny_1024_fold1_seed42.pt` | `a6b0f244dbf3a848d0c6cce02b3e2f7bd352cca850e24d2af7450bc37e64b026` |
| `models/convnext_tiny_1024/convnext_tiny_1024_fold2_seed42.pt` | `846082eff5645bdcd3736fb47ef674fdbf4e0b16c33c54a76de0d6da3d9fcf78` |
| `models/convnext_tiny_1024/convnext_tiny_1024_fold3_seed42.pt` | `f1deba9d0d3c14426cf81e06f6b3593ab633862dc620a85c806c94eea1c5e7c7` |
| `models/convnextv2_base_768/convnextv2_base_768_fold0_seed42.pt` | `7fe73e34fbd9a744266ae0f2b6533a497c323b6eede6aa856a1f4307ba7d6a8c` |
| `models/convnextv2_base_768/convnextv2_base_768_fold1_seed42.pt` | `5ff0d2d6be892345b5fb6d432f36dd402a3ca2f53b368c69b981675103c1f6bf` |
| `models/convnextv2_base_768/convnextv2_base_768_fold2_seed42.pt` | `dbed43a8d5d233c6b7e3a5178254a0a6d9b98e051eb34c6da40ea03a6849f36c` |
| `models/convnextv2_base_768/convnextv2_base_768_fold3_seed42.pt` | `738e50ba018b6e0281c285e15389222bd9885dd13007f5b4efce3a4f95faf13f` |
| `models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold0_seed42.pt` | `c3ad32d8727770cab8e9b7665ffa1a59838b7d54a3c4e5b865985cc4675e3f02` |
| `models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold1_seed42.pt` | `433a0015d9e983ad6c278b0090e14c9e300a6a6ce612e0fa53cedbdf1d88b4e0` |
| `models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold2_seed42.pt` | `c93313bc16974ab468c576a8ed0926ddb2b0d1aa5205f8ef1031ec69d65c271e` |
| `models/convnextv2_tiny_1024/convnextv2_tiny_1024_fold3_seed42.pt` | `c21d211893844daa0fabcbbc60d43059108d41dff6d6c29d1dfa7d5e90091562` |
