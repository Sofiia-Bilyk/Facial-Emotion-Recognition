# Model5: FER2013 and child results

Checkpoint: `best_model_200epoch_12022026.pt` (saved epoch 190).

![Overall accuracy](overall_accuracy.png)

| Dataset | Images | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| adults | 957 | 57.37% | 0.5688 |
| kids | 957 | 49.84% | 0.4215 |

Child metadata matched 957/957 images; 115 known participants. Missing metadata is shown as Unknown. Participants may contribute multiple images, so image counts are not independent participant counts. Small groups can produce unstable percentages. Demographic differences here are descriptive and are not causal evidence.

The folder named adults contains FER2013 comparison images whose ages are not verified. Differences between datasets also include photography, cropping, and collection conditions. Adult demographic breakdowns are unavailable. Macro F1 averages F1 equally across all seven expressions.

## Results by expression

![Expression comparison](expression_comparison.png)

### adults

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 56.25% | 56.25% | 56.25% | 176 |
| disgust | 93.02% | 36.04% | 51.95% | 111 |
| fear | 40.86% | 32.20% | 36.02% | 118 |
| happy | 73.12% | 80.00% | 76.40% | 170 |
| neutral | 55.95% | 52.22% | 54.02% | 180 |
| sad | 32.32% | 62.75% | 42.67% | 102 |
| surprise | 83.87% | 78.00% | 80.83% | 100 |

### kids

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 42.86% | 56.25% | 48.65% | 176 |
| disgust | 45.45% | 9.01% | 15.04% | 111 |
| fear | 45.45% | 8.47% | 14.29% | 118 |
| happy | 54.30% | 92.94% | 68.55% | 170 |
| neutral | 61.68% | 57.22% | 59.37% | 180 |
| sad | 35.87% | 32.35% | 34.02% | 102 |
| surprise | 48.48% | 64.00% | 55.17% | 100 |

![FER2013 comparison confusion matrix](adults_confusion.png)

![Children confusion matrix](kids_confusion.png)

## Child results by gender

![Accuracy by gender](child_gender.png)

| Gender | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Female | 47.79% | 611 | 72 |
| Male | 53.47% | 346 | 43 |

![Accuracy by gender and expression](child_gender_expression.png)

## Child results by race

![Accuracy by race](child_race.png)

| Race | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Asian | 53.51% | 114 | 14 |
| African American | 49.54% | 218 | 22 |
| Native Hawaiian or Other Pacific Islander | 75.00% | 8 | 1 |
| South Asian | 47.67% | 86 | 9 |
| Unknown | 50.00% | 152 | 19 |
| White | 48.81% | 379 | 50 |

![Accuracy by race and expression](child_race_expression.png)

## Child results by age

![Accuracy by age](child_age.png)

| Age | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| 2 | 75.00% | 4 | 1 |
| 3 | 52.78% | 36 | 5 |
| 4 | 46.15% | 247 | 31 |
| 5 | 54.05% | 444 | 54 |
| 6 | 43.55% | 186 | 21 |
| 7 | 45.45% | 11 | 1 |
| 8 | 28.57% | 7 | 1 |
| Unknown | 59.09% | 22 | 2 |

![Accuracy by age and expression](child_age_expression.png)

## Child results by ethnicity

![Accuracy by ethnicity](child_ethnicity.png)

| Ethnicity | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Hispanic or Latino | 50.00% | 152 | 19 |
| Unknown | 49.81% | 805 | 96 |

![Accuracy by ethnicity and expression](child_ethnicity_expression.png)

Detailed predictions and participant fields are stored only in the Git-excluded local_details folder. No source images are copied into this report folder.
