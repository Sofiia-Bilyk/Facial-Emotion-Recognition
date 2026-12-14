# Facial Emotion Recognition

A PyTorch project for classifying seven facial expressions: **angry, disgust, fear, happy, neutral, sad, and surprise**. It trains a custom convolutional neural network on 48 × 48 grayscale FER2013 images and explores how augmentation, class-weighted loss, and classifier size affect performance.

The default CNN has three convolutional blocks followed by global average pooling, dropout, and a seven-class output layer. Training uses horizontal flips and mild rotations; checkpoints are selected by validation macro F1. The best configuration achieved **62.84% validation accuracy** and **0.6028 validation macro F1**.

The project also compares five configurations on matched FER2013 and child test samples and includes a webcam demo with emotion illustrations and an adjustable prediction interval. The browser version is available at [sofiiabilyk.com/FacialEmotionRecognition](https://www.sofiiabilyk.com/FacialEmotionRecognition).

## Repository structure

| File or folder | Purpose |
| --- | --- |
| `dataset.py` | Loads images, creates a reproducible stratified training/validation split, and applies training augmentation. |
| `model.py` | Defines the default CNN and the larger-classifier variant; loads both checkpoint formats. |
| `train.py` | Trains the model, logs overall and per-expression validation metrics, and saves the best checkpoint. |
| `evaluate.py` | Evaluates a saved checkpoint on the FER2013 test set. |
| [dataviz/](dataviz/README.md) | Training figures, plotting scripts, and analysis of the baseline and subsequent experiments. |
| [Child Data Results/](<Child Data Results/README.md>) | Five-model comparisons, per-model reports, confusion matrices, and child demographic breakdowns. |
| [live_detection/](live_detection/README.md) | Local Flask webcam application, interface assets, face detection, inference, and browser-model export code. |
| `logs/` | Saved epoch metrics and per-expression metrics used to analyze training. |
| `data/` | Local FER2013 images, organized into `train/` and `test/` emotion folders; excluded from Git. |
| `best_models/` | Local history of selected checkpoints; excluded from Git. |
| `best_model.pt` | Checkpoint used by the local demo and default evaluation; excluded from Git. |

The child comparison images and source metadata remain outside the repository. Only aggregate results and figures are shared; participant-level prediction records and model checkpoints are Git-excluded. Each analysis folder contains its own README with detailed results.
