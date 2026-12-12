# Model3: FER2013 and child results

Checkpoint: `best_model_200epoch_12072026.pt` (saved epoch 192).

![Overall accuracy](overall_accuracy.png)

| Dataset | Images | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| adults | 957 | 56.01% | 0.5507 |
| kids | 957 | 44.41% | 0.3839 |

Child metadata matched 957/957 images; 115 known participants. Missing metadata is shown as Unknown. Participants may contribute multiple images, so image counts are not independent participant counts. Small groups can produce unstable percentages. Demographic differences here are descriptive and are not causal evidence.

The folder named adults contains FER2013 comparison images whose ages are not verified. Differences between datasets also include photography, cropping, and collection conditions. Adult demographic breakdowns are unavailable. Macro F1 averages F1 equally across all seven expressions.

## Results by expression

![Expression comparison](expression_comparison.png)

### adults

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 52.73% | 49.43% | 51.03% | 176 |
| disgust | 89.19% | 29.73% | 44.59% | 111 |
| fear | 36.84% | 35.59% | 36.21% | 118 |
| happy | 69.74% | 80.00% | 74.52% | 170 |
| neutral | 67.57% | 55.56% | 60.98% | 180 |
| sad | 29.59% | 56.86% | 38.93% | 102 |
| surprise | 78.43% | 80.00% | 79.21% | 100 |

### kids

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 42.86% | 40.91% | 41.86% | 176 |
| disgust | 77.78% | 6.31% | 11.67% | 111 |
| fear | 23.44% | 25.42% | 24.39% | 118 |
| happy | 49.06% | 91.76% | 63.93% | 170 |
| neutral | 54.66% | 48.89% | 51.61% | 180 |
| sad | 29.73% | 21.57% | 25.00% | 102 |
| surprise | 50.51% | 50.00% | 50.25% | 100 |

![FER2013 comparison confusion matrix](adults_confusion.png)

![Children confusion matrix](kids_confusion.png)

## Child results by gender

![Accuracy by gender](child_gender.png)

| Gender | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Female | 41.24% | 611 | 72 |
| Male | 50.00% | 346 | 43 |

![Accuracy by gender and expression](child_gender_expression.png)

## Child results by race

![Accuracy by race](child_race.png)

| Race | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Asian | 43.86% | 114 | 14 |
| African American | 42.66% | 218 | 22 |
| Native Hawaiian or Other Pacific Islander | 62.50% | 8 | 1 |
| South Asian | 43.02% | 86 | 9 |
| Unknown | 44.08% | 152 | 19 |
| White | 45.65% | 379 | 50 |

![Accuracy by race and expression](child_race_expression.png)

## Child results by age

![Accuracy by age](child_age.png)

| Age | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| 2 | 75.00% | 4 | 1 |
| 3 | 44.44% | 36 | 5 |
| 4 | 44.53% | 247 | 31 |
| 5 | 45.50% | 444 | 54 |
| 6 | 39.25% | 186 | 21 |
| 7 | 54.55% | 11 | 1 |
| 8 | 28.57% | 7 | 1 |
| Unknown | 59.09% | 22 | 2 |

![Accuracy by age and expression](child_age_expression.png)

## Child results by ethnicity

![Accuracy by ethnicity](child_ethnicity.png)

| Ethnicity | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Hispanic or Latino | 44.08% | 152 | 19 |
| Unknown | 44.47% | 805 | 96 |

![Accuracy by ethnicity and expression](child_ethnicity_expression.png)

Detailed predictions and participant fields are stored only in the Git-excluded local_details folder. No source images are copied into this report folder.
