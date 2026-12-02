# Horizontal augmentation results

This experiment trained the same CNN for 200 epochs with a 50% chance of horizontally flipping each training image when it was loaded. Validation preprocessing used the original images. The figures use the full logs from `200epoch_train_113020261642`, including all 1,400 per-expression rows.

## Learning over 200 epochs

![Training loss, validation loss, accuracy, and macro F1](01_learning_curves.png)

Validation macro F1 peaked at **0.5812 at epoch 127**, when validation accuracy was **59.75%**. This checkpoint is `best_models/best_model_200epoch_11302026.pt`. At epoch 200, training accuracy reached **79.96%**, validation accuracy was **57.97%**, and validation macro F1 was **0.5418**. Selecting the checkpoint by validation macro F1 preserves the stronger result at epoch 127.

## Comparison with the 200-epoch baseline

![Baseline and augmentation validation curves](02_baseline_comparison.png)

Dots mark the checkpoint selected by macro F1 in each run. Accuracy at those dots is measured at the same selected epoch.

| Metric | Baseline | Horizontal flips |
| --- | ---: | ---: |
| Selected epoch | 160 | 127 |
| Best validation macro F1 | 0.5420 | 0.5812 |
| Accuracy at selected epoch | 56.39% | 59.75% |
| Final validation macro F1 | 0.5234 | 0.5418 |
| Final training accuracy | 91.47% | 79.96% |
| Recorded epoch time | 4.26 hours | 16.75 hours |

The augmented run improved selected-checkpoint macro F1 by **0.0391** and selected-checkpoint accuracy by **3.37 percentage points**. Its lower final training accuracy and higher validation scores are consistent with reduced overfitting. These results compare one run per configuration on the same validation split. The difference in recorded runtime includes machine and run conditions as well as augmentation work, so these measurements alone cannot attribute the extra time to flips.

## Validation by expression

![All seven expression validation recall curves](recall_all_expressions.png)

Each point represents a measured epoch. All charts use a 0–100% recall scale and the same expression colors as the baseline figures. Recall measures the fraction of an expression's actual validation examples correctly recognized.

At the selected epoch 127, happy had the highest recall (**77.63%**). Disgust recall was **50.77%**, corresponding to **33 of 65** images, compared with **24 of 65** at the baseline's selected epoch 160. Fear remained difficult at **36.75% recall**.

| Expression | Precision at epoch 127 | Recall at epoch 127 | F1 at epoch 127 | Validation examples |
| --- | ---: | ---: | ---: | ---: |
| Angry | 56.54% | 46.91% | 51.28% | 599 |
| Disgust | 66.00% | 50.77% | 57.39% | 65 |
| Fear | 46.22% | 36.75% | 40.94% | 615 |
| Happy | 79.47% | 77.63% | 78.54% | 1,082 |
| Neutral | 48.20% | 64.83% | 55.29% | 745 |
| Sad | 48.67% | 53.18% | 50.83% | 724 |
| Surprise | 77.38% | 68.28% | 72.54% | 476 |

![Angry](recall_angry.png)

![Disgust](recall_disgust.png)

![Fear](recall_fear.png)

![Happy](recall_happy.png)

![Neutral](recall_neutral.png)

![Sad](recall_sad.png)

![Surprise](recall_surprise.png)

The figure code is in [plot_augmentation.py](plot_augmentation.py), which reuses the shared plotting functions in the parent folder. [comparison_summary.csv](comparison_summary.csv) records the aggregate comparison. All results here are validation measurements.
