# Class-weighted loss results

This experiment trained the CNN for 200 epochs with horizontal flips and class-weighted cross-entropy. Weights were calculated from training class counts using inverse square roots, then normalized to have a mean of one. Disgust received the largest weight (2.438), while happy received the smallest (0.600). Validation images and validation loss remained unweighted.

The figures use `logs/200epoch_train_120120261709`, including all 200 epochs and 1,400 per-expression measurements. The comparison uses the augmentation-only run `200epoch_train_113020261642`.

## Learning over 200 epochs

![Training and validation learning curves](01_learning_curves.png)

Validation macro F1 peaked at **0.5822 at epoch 168**, with **58.48% validation accuracy** and **76.34% training accuracy**. The selected checkpoint is `best_models/best_model_200epoch_12012026.pt`.

By epoch 200, training accuracy reached **78.67%**, validation accuracy was **58.08%**, and validation macro F1 fell to **0.5577**. Continued improvement on training images did not produce a better validation checkpoint.

Training loss uses class weights, while validation loss does not. Their numerical levels therefore reflect different objectives as well as different image sets; the gap should not be interpreted as a direct measurement of overfitting alone.

## Comparison with augmentation only

![Augmentation-only and class-weighted validation curves](02_baseline_comparison.png)

Dots identify the checkpoint selected by maximum validation macro F1 for each run. Accuracy at each dot comes from that same epoch, rather than the epoch with maximum accuracy.

| Metric | Augmentation only | Augmentation + class weights |
| --- | ---: | ---: |
| Selected epoch | 127 | 168 |
| Best validation macro F1 | 0.5812 | 0.5822 |
| Accuracy at selected epoch | 59.75% | 58.48% |
| Final validation macro F1 | 0.5418 | 0.5577 |
| Final training accuracy | 79.96% | 78.67% |
| Recorded epoch time | 16.75 hours | 6.19 hours |

Class weighting increased selected-checkpoint macro F1 by **0.0010**, while accuracy decreased by **1.28 percentage points**. This is a small overall change with substantial differences between expressions. One run per configuration cannot establish a reliable improvement across repeated training runs. Recorded runtimes include machine and execution conditions, so the time difference cannot be attributed to class weighting alone.

## Validation by expression

![All seven expression validation curves](recall_all_expressions.png)

Each point represents a measured epoch, joined by lines. All expression figures use the same colors as the earlier figures and a 0–100% recall scale. Recall is the fraction of actual validation examples of an expression that the model correctly recognized.

At epoch 168, disgust recall was **53.85% (35 of 65 images)**, compared with **50.77% (33 of 65)** at the augmentation-only checkpoint. Disgust F1 increased from **57.39% to 64.81%**. Angry recall also increased, but sad recall fell from **53.18% to 35.22%**. Class weighting shifted which expressions the model recognized well.

| Expression | Precision at epoch 168 | Recall at epoch 168 | F1 at epoch 168 | Augmentation-only F1 at epoch 127 | Validation examples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Angry | 44.91% | 64.77% | 53.04% | 51.28% | 599 |
| Disgust | 81.40% | 53.85% | 64.81% | 57.39% | 65 |
| Fear | 39.94% | 42.60% | 41.23% | 40.94% | 615 |
| Happy | 82.94% | 74.58% | 78.54% | 78.54% | 1,082 |
| Neutral | 52.77% | 56.24% | 54.45% | 55.29% | 745 |
| Sad | 51.41% | 35.22% | 41.80% | 50.83% | 724 |
| Surprise | 73.33% | 73.95% | 73.64% | 72.54% | 476 |

![Angry](recall_angry.png)

![Disgust](recall_disgust.png)

![Fear](recall_fear.png)

![Happy](recall_happy.png)

![Neutral](recall_neutral.png)

![Sad](recall_sad.png)

![Surprise](recall_surprise.png)

The code is in [plot_class_weighted.py](plot_class_weighted.py), which reuses the shared plotting functions in the parent folder. [comparison_summary.csv](comparison_summary.csv) contains the aggregate comparison. All reported scores are validation measurements; these figures do not establish test-set performance.
