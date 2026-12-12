# Model1: FER2013 and child results

Checkpoint: `best_model_200epoch_11142026.pt` (saved epoch 160).

![Overall accuracy](overall_accuracy.png)

| Dataset | Images | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| adults | 957 | 50.89% | 0.5125 |
| kids | 957 | 38.04% | 0.3339 |

Child metadata matched 957/957 images; 115 known participants. Missing metadata is shown as Unknown. Participants may contribute multiple images, so image counts are not independent participant counts. Small groups can produce unstable percentages. Demographic differences here are descriptive and are not causal evidence.

The folder named adults contains FER2013 comparison images whose ages are not verified. Differences between datasets also include photography, cropping, and collection conditions. Adult demographic breakdowns are unavailable. Macro F1 averages F1 equally across all seven expressions.

## Results by expression

![Expression comparison](expression_comparison.png)

### adults

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 59.17% | 40.34% | 47.97% | 176 |
| disgust | 92.50% | 33.33% | 49.01% | 111 |
| fear | 33.64% | 30.51% | 32.00% | 118 |
| happy | 65.70% | 66.47% | 66.08% | 170 |
| neutral | 52.60% | 50.56% | 51.56% | 180 |
| sad | 25.00% | 58.82% | 35.09% | 102 |
| surprise | 75.24% | 79.00% | 77.07% | 100 |

### kids

| Expression | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| angry | 37.68% | 29.55% | 33.12% | 176 |
| disgust | 61.54% | 7.21% | 12.90% | 111 |
| fear | 20.75% | 9.32% | 12.87% | 118 |
| happy | 45.64% | 80.00% | 58.12% | 170 |
| neutral | 52.29% | 31.67% | 39.45% | 180 |
| sad | 20.26% | 45.10% | 27.96% | 102 |
| surprise | 45.38% | 54.00% | 49.32% | 100 |

![FER2013 comparison confusion matrix](adults_confusion.png)

![Children confusion matrix](kids_confusion.png)

## Child results by gender

![Accuracy by gender](child_gender.png)

| Gender | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Female | 35.68% | 611 | 72 |
| Male | 42.20% | 346 | 43 |

![Accuracy by gender and expression](child_gender_expression.png)

## Child results by race

![Accuracy by race](child_race.png)

| Race | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Asian | 36.84% | 114 | 14 |
| African American | 38.07% | 218 | 22 |
| Native Hawaiian or Other Pacific Islander | 50.00% | 8 | 1 |
| South Asian | 31.40% | 86 | 9 |
| Unknown | 43.42% | 152 | 19 |
| White | 37.47% | 379 | 50 |

![Accuracy by race and expression](child_race_expression.png)

## Child results by age

![Accuracy by age](child_age.png)

| Age | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| 2 | 25.00% | 4 | 1 |
| 3 | 50.00% | 36 | 5 |
| 4 | 35.22% | 247 | 31 |
| 5 | 38.74% | 444 | 54 |
| 6 | 36.56% | 186 | 21 |
| 7 | 36.36% | 11 | 1 |
| 8 | 42.86% | 7 | 1 |
| Unknown | 50.00% | 22 | 2 |

![Accuracy by age and expression](child_age_expression.png)

## Child results by ethnicity

![Accuracy by ethnicity](child_ethnicity.png)

| Ethnicity | Accuracy | Images | Known participants |
| --- | --- | --- | --- |
| Hispanic or Latino | 43.42% | 152 | 19 |
| Unknown | 37.02% | 805 | 96 |

![Accuracy by ethnicity and expression](child_ethnicity_expression.png)

Detailed predictions and participant fields are stored only in the Git-excluded local_details folder. No source images are copied into this report folder.
