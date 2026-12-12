# Child data comparison

Evaluate up to five existing CNN checkpoints on the same external comparison images. Each Model folder receives an illustrated README, aggregate JSON statistics, and PNG figures. [comparison.md](comparison.md) compares all evaluated models and is refreshed after each evaluation.

Images are read directly from `C:\Coding\ML\DataFER\comparison_data\adults` and `kids`. Child metadata is matched by filename stem against CSV files under `C:\Coding\ML\DataFER\Raw Child Data`. Images are never copied into this project. No augmentation is applied during evaluation. Input images must already be 48 × 48; images are converted to grayscale tensors in memory.

From the project root, run:

```powershell
py "Child Data Results/compare_models.py" --model Model1 --checkpoint "best_models/best_model_200epoch_11302026.pt"
```

Choose Model1 through Model5 and the checkpoint you want to test. Reusing a model slot replaces its report and detailed predictions. The script does not train models or change the main best_model.pt. Both the original global-average-pooling CNN and the larger Flatten → Linear(4608, 128) classifier are supported automatically. Other architectures require a corresponding loader.

Optional `--data-dir` and `--metadata-dir` arguments override the external paths. Keep input images and metadata identical for all five evaluations. The comparison report flags differing input fingerprints.

Reports include overall accuracy and macro F1, per-expression precision/recall/F1, normalized confusion matrices with counts, and child accuracy by gender, race, age, ethnicity, and each of these groups within each expression. Group tables show image counts and known participant counts. Missing metadata is retained as Unknown; conflicting metadata fails explicitly.

The adults folder is a FER2013 comparison sample, not verified adult-only data. Differences reflect age and dataset conditions. Child participants contribute multiple images, and demographic group sizes and emotion distributions may differ. These descriptive statistics do not establish causal age or demographic effects. No adult demographic statistics are inferred.

Participant identifiers, filenames, and image-level predictions are saved inside each model's local_details folder, excluded from Git by the local .gitignore. Aggregate demographic reports can still describe small groups; review them before sharing publicly. No individual images appear in generated figures.

Dependencies: PyTorch, torchvision, Pillow, NumPy, and Matplotlib (already used in this project).

## Saved experiment checkpoints

The numbered command aliases (Model1–Model5) map to the descriptive folders below. Each folder contains one local checkpoint. Model1 uses the original 200-epoch run; its best epoch and score match the original 500-epoch run. Class-weighted and larger-classifier experiments also include flips and rotations respectively.

| Folder | Checkpoint | Selected epoch | Validation macro F1 |
| --- | --- | ---: | ---: |
| Model1 - Original | best_model_200epoch_11142026.pt | 160 | 0.5420 |
| Model2 - Horizontal flips | best_model_200epoch_11302026.pt | 127 | 0.5812 |
| Model3 - Larger classifier | best_model_200epoch_12072026.pt | 192 | 0.5743 |
| Model4 - Class-weighted loss | best_model_200epoch_12012026.pt | 168 | 0.5822 |
| Model5 - Flips and rotations | best_model_200epoch_12022026.pt | 190 | 0.6028 |
