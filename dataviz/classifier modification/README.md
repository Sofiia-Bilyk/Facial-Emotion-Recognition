# Larger classifier experiment

Replacing global average pooling with a larger fully connected classifier did not improve validation performance in this experiment. The best validation accuracy at the checkpoint selected by macro F1 decreased from **62.84% to 60.80%**, and macro F1 decreased from **0.6028 to 0.5743**.

## What changed

The original classifier compressed each of the 128 feature maps into one number before predicting seven expressions. The new classifier preserved all spatial values:

```text
Original: 128 × 6 × 6 → global average pooling → 128 → dropout(0.3) → 7
Modified: 128 × 6 × 6 → flatten → 4,608 → linear(128) → ReLU → dropout(0.3) → 7
```

This increased the total learnable parameters from **93,799 to 683,751**, about 7.3 times as many. Both configurations used the same three convolutional blocks, horizontal flips, random rotations between −10° and +10°, ordinary cross-entropy, and 200 epochs.

The figures use all 200 epochs and 1,400 per-expression measurements from `logs/200epoch_train_120720262025`. The comparison uses `logs/200epoch_train_120220260846`.

## Learning over 200 epochs

![Loss, accuracy, and macro F1 for the larger classifier](01_learning_curves.png)

The larger classifier reached its best validation macro F1 at **epoch 192**. At that epoch, training accuracy was **69.68%**, validation accuracy was **60.80%**, validation macro F1 was **0.5743**, and validation loss was **1.3251**. The saved checkpoint is `best_models/best_model_200epoch_12072026.pt`.

At epoch 200, training accuracy was **69.85%**, validation accuracy was **60.57%**, and validation macro F1 was **0.5525**. The final epoch therefore did not outperform the selected checkpoint.

## Comparison with the original classifier

![Original versus larger classifier validation curves](02_baseline_comparison.png)

Dots mark the checkpoint selected by maximum validation macro F1 in each run. The accuracy comparison uses those same selected epochs, rather than independently selecting maximum accuracy.

| Metric | Original classifier | Larger classifier |
| --- | ---: | ---: |
| Selected epoch | 190 | 192 |
| Validation accuracy at selected epoch | 62.84% | 60.80% |
| Validation macro F1 at selected epoch | 0.6028 | 0.5743 |
| Training accuracy at selected epoch | 65.49% | 69.68% |
| Validation loss at selected epoch | 1.0213 | 1.3251 |
| Final validation macro F1 | 0.5882 | 0.5525 |
| Final training accuracy | 66.01% | 69.85% |
| Recorded epoch time | 11.23 hours | 4.27 hours |

At the selected checkpoints, the larger classifier increased training accuracy by **4.19 percentage points**, while validation accuracy decreased by **2.04 percentage points** and macro F1 decreased by **0.0284**. This pattern is consistent with increased overfitting: the extra capacity improved fitting of training images without improving validation generalization.

Training accuracy is measured on randomly augmented images during model updates, whereas validation accuracy uses unaugmented images in evaluation mode. Their gap alone is therefore not a controlled measure of overfitting. This is one run per configuration, so repeated runs would be needed to assess consistency. Recorded runtime includes machine and execution conditions; the shorter observed time does not establish that the larger classifier is computationally faster.

## Validation by expression

![All seven expression validation curves](recall_all_expressions.png)

The expression curves show recall: the fraction of actual validation examples of an expression recognized correctly. Points represent measured epochs and are joined by lines. All charts use a 0–100% scale and the expression colors used in earlier reports.

At epoch 192, happy had the highest recall (**83.27%**), followed by surprise (**79.62%**). Surprise recall increased relative to the original model's **74.37%**, but its F1 declined because precision decreased. F1 declined for all seven expressions. Disgust recall was **36.92%**, corresponding to **24 of 65** images, compared with **28 of 65** for the original classifier at its selected checkpoint.

| Expression | Precision at epoch 192 | Recall at epoch 192 | F1 at epoch 192 | Original F1 at epoch 190 | Validation examples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Angry | 57.36% | 50.75% | 53.85% | 56.02% | 599 |
| Disgust | 70.59% | 36.92% | 48.48% | 54.90% | 65 |
| Fear | 38.97% | 34.47% | 36.58% | 41.62% | 615 |
| Happy | 80.88% | 83.27% | 82.06% | 82.79% | 1,082 |
| Neutral | 56.96% | 54.90% | 55.91% | 57.18% | 745 |
| Sad | 46.64% | 53.73% | 49.94% | 53.45% | 724 |
| Surprise | 71.24% | 79.62% | 75.20% | 75.97% | 476 |

![Angry](recall_angry.png)

![Disgust](recall_disgust.png)

![Fear](recall_fear.png)

![Happy](recall_happy.png)

![Neutral](recall_neutral.png)

![Sad](recall_sad.png)

![Surprise](recall_surprise.png)

## Interpretation

The original global-average-pooling classifier remains the stronger option based on these validation results. Preserving all spatial features added capacity but did not improve performance in this run. This experiment remains useful evidence that a larger classifier does not necessarily generalize better.

These figures do not measure test-set or child-data performance. The code is in [plot_classifier.py](plot_classifier.py), and [comparison_summary.csv](comparison_summary.csv) stores the aggregate comparison.
