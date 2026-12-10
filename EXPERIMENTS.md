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

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
