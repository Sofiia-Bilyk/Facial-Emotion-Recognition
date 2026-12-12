# Comparison across models

![Model accuracy comparison](model_comparison.png)

| Model | FER2013 accuracy | Child accuracy | FER2013 macro F1 | Child macro F1 |
| --- | --- | --- | --- | --- |
| Original | 50.89% | 38.04% | 0.5125 | 0.3339 |
| Horizontal flips | 54.96% | 45.04% | 0.5451 | 0.3696 |
| Larger classifier | 56.01% | 44.41% | 0.5507 | 0.3839 |
| Class-weighted loss | 56.43% | 45.14% | 0.5613 | 0.3700 |
| Flips and rotations | 57.37% | 49.84% | 0.5688 | 0.4215 |

Only evaluated models appear. FER2013 images are not age-verified adults. Dataset differences include collection and preprocessing conditions as well as age.
