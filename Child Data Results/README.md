# Facial expression recognition: FER2013 and children

This folder compares five CNN training configurations on two fixed test samples: **957 FER2013 images and 957 child images**, with matching image counts for each of the seven expressions. Each configuration uses its checkpoint selected by validation macro F1. Test images receive no random augmentation.

![Accuracy across five model configurations on FER2013 and child images](model_comparison.png)

**Flips and rotations performed best on both samples:** 57.37% accuracy on FER2013 and 49.84% on child images. Every configuration scored lower on the child sample. Full accuracy and macro F1 results are in [Comparison across models](comparison.md).

| Configuration | What changed | FER2013 accuracy | Child accuracy |
| --- | --- | ---: | ---: |
| [Original](<Model1 - Original/README.md>) | Baseline CNN with global average pooling | 50.89% | 38.04% |
| [Horizontal flips](<Model2 - Horizontal flips/README.md>) | Random horizontal flips during training | 54.96% | 45.04% |
| [Larger classifier](<Model3 - Larger classifier/README.md>) | Flattened feature maps and an extra dense layer, with flips and rotations | 56.01% | 44.41% |
| [Class-weighted loss](<Model4 - Class-weighted loss/README.md>) | More weight for underrepresented training classes, with horizontal flips | 56.43% | 45.14% |
| [Flips and rotations](<Model5 - Flips and rotations/README.md>) | Horizontal flips and random rotations up to 10 degrees | **57.37%** | **49.84%** |

Each linked model report includes expression-level precision, recall and F1, confusion matrices, and child accuracy by gender, race, age, and ethnicity. Demographic figures also break results down by expression and show sample counts. Missing demographic values appear as **Unknown**.

Only aggregate reports and figures are shared. Source photos, participant records, detailed predictions, and model checkpoints remain local and are excluded from Git. [compare_models.py](compare_models.py) generates the evaluations and reports without copying the source images.
