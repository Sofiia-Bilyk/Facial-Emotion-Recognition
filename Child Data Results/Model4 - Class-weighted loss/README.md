# Model4: FER2013 and child results

Checkpoint: `best_model_200epoch_12012026.pt` (saved epoch 168).

![Overall accuracy](overall_accuracy.png)

| Dataset | Images | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| adults | 957 | 56.43% | 0.5613 |
| kids | 957 | 45.14% | 0.3700 |

Child metadata matched 957/957 images; 115 known participants. Missing metadata is shown as Unknown. Participants may contribute multiple images, so image counts are not independent participant counts. Small groups can produce unstable percentages. Demographic differences here are descriptive and are not causal evidence.

The folder named adults contains FER2013 comparison images whose ages are not verified. Differences between datasets also include photography, cropping, and collection conditions. Adult demographic breakdowns are unavailable. Macro F1 averages F1 equally across all seven expressions.

## Results by expression

![Expression comparison](expression_comparison.png)

### adults

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 47.33% | 65.34% | 54.89% | 176 |
| disgust | 94.00% | 42.34% | 58.39% | 111 |
| fear | 37.14% | 44.07% | 40.31% | 118 |
| happy | 73.05% | 71.76% | 72.40% | 170 |
| neutral | 57.58% | 52.78% | 55.07% | 180 |
| sad | 33.00% | 32.35% | 32.67% | 102 |
| surprise | 82.61% | 76.00% | 79.17% | 100 |

### kids

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 34.58% | 57.95% | 43.31% | 176 |
| disgust | 25.00% | 3.60% | 6.30% | 111 |
| fear | 23.08% | 10.17% | 14.12% | 118 |
| happy | 58.44% | 79.41% | 67.33% | 170 |
| neutral | 58.64% | 52.78% | 55.56% | 180 |
| sad | 27.91% | 11.76% | 16.55% | 102 |
| surprise | 45.57% | 72.00% | 55.81% | 100 |

![FER2013 comparison confusion matrix](adults_confusion.png)

![Children confusion matrix](kids_confusion.png)

## Child results by gender

![Accuracy by gender](child_gender.png)

| Gender | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Female | 43.70% | 611 | 72 |
| Male | 47.69% | 346 | 43 |

![Accuracy by gender and expression](child_gender_expression.png)

## Child results by race

![Accuracy by race](child_race.png)

| Race | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Asian | 42.98% | 114 | 14 |
| African American | 46.33% | 218 | 22 |
| Native Hawaiian or Other Pacific Islander | 75.00% | 8 | 1 |
| South Asian | 47.67% | 86 | 9 |
| Unknown | 49.34% | 152 | 19 |
| White | 42.22% | 379 | 50 |

![Accuracy by race and expression](child_race_expression.png)

## Child results by age

![Accuracy by age](child_age.png)

| Age | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| 2 | 50.00% | 4 | 1 |
| 3 | 52.78% | 36 | 5 |
| 4 | 42.11% | 247 | 31 |
| 5 | 47.52% | 444 | 54 |
| 6 | 40.86% | 186 | 21 |
| 7 | 45.45% | 11 | 1 |
| 8 | 28.57% | 7 | 1 |
| Unknown | 59.09% | 22 | 2 |

![Accuracy by age and expression](child_age_expression.png)

## Child results by ethnicity

![Accuracy by ethnicity](child_ethnicity.png)

| Ethnicity | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Hispanic or Latino | 49.34% | 152 | 19 |
| Unknown | 44.35% | 805 | 96 |

![Accuracy by ethnicity and expression](child_ethnicity_expression.png)

Detailed predictions and participant fields are stored only in the Git-excluded local_details folder. No source images are copied into this report folder.
