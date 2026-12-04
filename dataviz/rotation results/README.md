# Horizontal flips and mild rotations

This experiment trained the same CNN for 200 epochs with horizontal flips (50% probability) and a random rotation between −10° and +10° on each training-image load. Training used ordinary cross-entropy without class weights. Validation images received no random augmentation.

The figures use all 200 epochs and 1,400 expression-level measurements from `logs/200epoch_train_120220260846`. The comparison is the earlier flips-only run, `200epoch_train_113020261642`.

## Learning over 200 epochs

![Loss, accuracy, and validation macro F1](01_learning_curves.png)

The best validation macro F1 was **0.6028 at epoch 190**, with **62.84% validation accuracy** and **65.49% training accuracy**. This checkpoint was saved as `best_models/best_model_200epoch_12022026.pt`.

At epoch 200, training accuracy reached **66.01%**, validation accuracy was **62.52%**, and macro F1 was **0.5882**. The saved epoch-190 checkpoint therefore performed better by the selection metric than the final epoch.

Training accuracy is measured on randomly augmented images during model updates. Validation accuracy uses unaugmented images in evaluation mode, so their difference is not a perfectly controlled measurement of overfitting.

## Comparison with horizontal flips only

![Flips-only versus flips and rotations](02_baseline_comparison.png)

Dots identify the checkpoint selected by maximum validation macro F1 in each run. Accuracy at those dots is measured at that same selected epoch, not independently selected for maximum accuracy.

| Metric | Flips only | Flips + rotations |
| --- | ---: | ---: |
| Selected epoch | 127 | 190 |
| Best validation macro F1 | 0.5812 | 0.6028 |
| Accuracy at selected epoch | 59.75% | 62.84% |
| Final validation macro F1 | 0.5418 | 0.5882 |
| Final training accuracy | 79.96% | 66.01% |
| Recorded epoch time | 16.75 hours | 11.23 hours |

Adding rotations improved selected-checkpoint validation accuracy by **3.09 percentage points** and macro F1 by **0.0216**. The lower training accuracy alongside stronger validation performance is consistent with augmentation making training harder while helping generalization. This compares one run per configuration; repeated runs would be needed to assess consistency. Recorded runtime depends on machine and execution conditions and cannot isolate the cost of rotations.

## Validation by expression

![All expression validation curves](recall_all_expressions.png)

Each plotted point is a measured epoch, joined by lines. Colors match the earlier expression figures, and every chart uses a 0–100% recall scale. Recall measures the fraction of actual images of an expression correctly recognized.

At epoch 190, happy had the highest recall (**83.36%**). Disgust recall was **43.08%**, or **28 of 65** validation images, compared with **33 of 65** for flips only at its selected epoch. Fear recall remained **36.75%**. Six expressions improved in F1 compared with the selected flips-only checkpoint; disgust declined.

| Expression | Precision at epoch 190 | Recall at epoch 190 | F1 at epoch 190 | Flips-only F1 at epoch 127 | Validation examples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Angry | 54.98% | 57.10% | 56.02% | 51.28% | 599 |
| Disgust | 75.68% | 43.08% | 54.90% | 57.39% | 65 |
| Fear | 47.98% | 36.75% | 41.62% | 40.94% | 615 |
| Happy | 82.22% | 83.36% | 82.79% | 78.54% | 1,082 |
| Neutral | 57.45% | 56.91% | 57.18% | 55.29% | 745 |
| Sad | 48.59% | 59.39% | 53.45% | 50.83% | 724 |
| Surprise | 77.63% | 74.37% | 75.97% | 72.54% | 476 |

![Angry](recall_angry.png)

![Disgust](recall_disgust.png)

![Fear](recall_fear.png)

![Happy](recall_happy.png)

![Neutral](recall_neutral.png)

![Sad](recall_sad.png)

![Surprise](recall_surprise.png)

The figure code is [plot_rotation.py](plot_rotation.py), which reuses the parent folder's plotting functions. [comparison_summary.csv](comparison_summary.csv) stores the aggregate comparison. These are validation results; test and child-data performance are not measured by these figures.
