# Model2: FER2013 and child results

Checkpoint: `best_model_200epoch_11302026.pt` (saved epoch 127).

![Overall accuracy](overall_accuracy.png)

| Dataset | Images | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| adults | 957 | 54.96% | 0.5451 |
| kids | 957 | 45.04% | 0.3696 |

Child metadata matched 957/957 images; 115 known participants. Missing metadata is shown as Unknown. Participants may contribute multiple images, so image counts are not independent participant counts. Small groups can produce unstable percentages. Demographic differences here are descriptive and are not causal evidence.

The folder named adults contains FER2013 comparison images whose ages are not verified. Differences between datasets also include photography, cropping, and collection conditions. Adult demographic breakdowns are unavailable. Macro F1 averages F1 equally across all seven expressions.

## Results by expression

![Expression comparison](expression_comparison.png)

### adults

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 57.69% | 51.14% | 54.22% | 176 |
| disgust | 91.11% | 36.94% | 52.56% | 111 |
| fear | 36.63% | 31.36% | 33.79% | 118 |
| happy | 69.36% | 70.59% | 69.97% | 170 |
| neutral | 48.54% | 64.44% | 55.37% | 180 |
| sad | 32.91% | 50.98% | 40.00% | 102 |
| surprise | 82.35% | 70.00% | 75.68% | 100 |

### kids

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 36.20% | 45.45% | 40.30% | 176 |
| disgust | 38.46% | 4.50% | 8.06% | 111 |
| fear | 32.14% | 7.63% | 12.33% | 118 |
| happy | 51.63% | 92.94% | 66.39% | 170 |
| neutral | 54.97% | 58.33% | 56.60% | 180 |
| sad | 25.23% | 26.47% | 25.84% | 102 |
| surprise | 51.65% | 47.00% | 49.21% | 100 |

![FER2013 comparison confusion matrix](adults_confusion.png)

![Children confusion matrix](kids_confusion.png)

## Child results by gender

![Accuracy by gender](child_gender.png)

| Gender | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Female | 44.19% | 611 | 72 |
| Male | 46.53% | 346 | 43 |

![Accuracy by gender and expression](child_gender_expression.png)

## Child results by race

![Accuracy by race](child_race.png)

| Race | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Asian | 44.74% | 114 | 14 |
| African American | 45.41% | 218 | 22 |
| Native Hawaiian or Other Pacific Islander | 50.00% | 8 | 1 |
| South Asian | 40.70% | 86 | 9 |
| Unknown | 49.34% | 152 | 19 |
| White | 44.06% | 379 | 50 |

![Accuracy by race and expression](child_race_expression.png)

## Child results by age

![Accuracy by age](child_age.png)

| Age | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| 2 | 50.00% | 4 | 1 |
| 3 | 52.78% | 36 | 5 |
| 4 | 40.89% | 247 | 31 |
| 5 | 47.07% | 444 | 54 |
| 6 | 43.01% | 186 | 21 |
| 7 | 45.45% | 11 | 1 |
| 8 | 42.86% | 7 | 1 |
| Unknown | 54.55% | 22 | 2 |

![Accuracy by age and expression](child_age_expression.png)

## Child results by ethnicity

![Accuracy by ethnicity](child_ethnicity.png)

| Ethnicity | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Hispanic or Latino | 49.34% | 152 | 19 |
| Unknown | 44.22% | 805 | 96 |

![Accuracy by ethnicity and expression](child_ethnicity_expression.png)

Detailed predictions and participant fields are stored only in the Git-excluded local_details folder. No source images are copied into this report folder.
