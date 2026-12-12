"""Evaluate existing CNN checkpoints on external FER2013 and child images."""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

# Avoid competing Intel OpenMP runtimes in the project's Anaconda environment.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parent
MODEL_FOLDERS = {
    "Model1": "Model1 - Original",
    "Model2": "Model2 - Horizontal flips",
    "Model3": "Model3 - Larger classifier",
    "Model4": "Model4 - Class-weighted loss",
    "Model5": "Model5 - Flips and rotations",
}
sys.path.insert(0, str(ROOT.parent))
from model import model_from_checkpoint

CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
FIELDS = {"gender": "participant-1-gender", "race": "participant-1-race",
          "ethnicity": "participant-1-ethnicity", "age": "participant-1-age_years",
          "participant": "participant-1-id"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_metadata(directory):
    records = {}
    for path in sorted(directory.rglob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = Path(row.get("file_name", "")).stem.casefold()
                if not name:
                    continue
                values = {key: (row.get(field) or "").strip() or "Unknown"
                          for key, field in FIELDS.items()}
                if name in records and records[name] != values:
                    raise ValueError(f"Conflicting metadata for filename {name}")
                records[name] = values
    if not records:
        raise ValueError(f"No usable session metadata found in {directory}")
    return records


class ComparisonImages(Dataset):
    def __init__(self, directory, classes):
        self.samples = []
        for label, expression in enumerate(classes):
            paths = sorted(p for p in (directory / expression).iterdir()
                           if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if not paths:
                raise ValueError(f"No images in {directory / expression}")
            self.samples.extend((p, label) for p in paths)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            if image.size != (48, 48):
                raise ValueError(f"Expected 48 x 48 image: {path}")
            pixels = ToTensor()(image.convert("L"))
        return pixels, label, index


def score(rows, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for row in rows:
        matrix[row["actual"], row["predicted"]] += 1
    tp = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = tp / np.maximum(predicted, 1)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * tp / np.maximum(support + predicted, 1)
    return {"accuracy": float(tp.sum() / max(matrix.sum(), 1)),
            "macro_f1": float(f1.mean()), "images": len(rows),
            "classes": [{"expression": name, "precision": float(precision[i]),
                         "recall": float(recall[i]), "f1": float(f1[i]),
                         "support": int(support[i])} for i, name in enumerate(classes)]}, matrix


def save(fig, output, name):
    fig.savefig(output / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def table(headers, rows):
    def clean(value):
        return str(value).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(clean, headers)) + " |",
                       "| " + " | ".join(["---"] * len(headers)) + " |"] +
                      ["| " + " | ".join(map(clean, row)) + " |" for row in rows])


def race_label(value):
    if value.casefold() in {"black", "black or african american", "african american", "afro american"}:
        return "African American"
    return value


def demographic_report(rows, classes, output):
    sections = []
    aggregates = []
    for field in ("gender", "race", "age", "ethnicity"):
        groups = defaultdict(list)
        for row in rows:
            label = race_label(row[field]) if field == "race" else row[field]
            groups[label].append(row)
        def order(value):
            try:
                return (0, float(value))
            except ValueError:
                return (1, value)
        names = sorted(groups, key=order)
        stats = []
        grid = np.full((len(names), len(classes)), np.nan)
        support_grid = np.zeros(grid.shape, dtype=int)
        for i, name in enumerate(names):
            group = groups[name]
            accuracy = sum(r["correct"] for r in group) / len(group)
            participants = len({r["participant"] for r in group if r["participant"] != "Unknown"})
            stats.append((name, f"{accuracy:.2%}", len(group), participants))
            aggregates.append({"field": field, "group": name, "accuracy": accuracy,
                               "images": len(group), "participants": participants})
            for j in range(len(classes)):
                subset = [r for r in group if r["actual"] == j]
                if subset:
                    grid[i, j] = sum(r["correct"] for r in subset) / len(subset)
                    support_grid[i, j] = len(subset)
        fig, ax = plt.subplots(figsize=(9, max(3.5, len(names) * .55)), layout="constrained")
        bars = ax.barh(names, [sum(r["correct"] for r in groups[n]) / len(groups[n]) for n in names], color="#2166ac")
        ax.bar_label(bars, labels=[f"{s[1]} (n={s[2]}, participants={s[3]})" for s in stats], padding=4, fontsize=8)
        ax.set(xlim=(0, 1.45), xlabel="Child image accuracy", title=f"Child accuracy by {field}")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks([0, .25, .5, .75, 1])
        save(fig, output, f"child_{field}.png")
        fig, ax = plt.subplots(figsize=(10, max(3.5, len(names) * .65)), layout="constrained")
        picture = ax.imshow(np.ma.masked_invalid(grid), vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_title(f"Child accuracy by {field} and expression")
        for i in range(len(names)):
            for j in range(len(classes)):
                value = grid[i, j]
                label = "No data" if np.isnan(value) else f"{value:.0%}\nn={support_grid[i,j]}"
                ax.text(j, i, label, ha="center", va="center", fontsize=8,
                        color="white" if not np.isnan(value) and value > .6 else "black")
        fig.colorbar(picture, ax=ax, format=PercentFormatter(1))
        save(fig, output, f"child_{field}_expression.png")
        sections.append(f"## Child results by {field}\n\n![Accuracy by {field}](child_{field}.png)\n\n" +
                        table([field.title(), "Accuracy", "Images", "Known participants"], stats) +
                        f"\n\n![Accuracy by {field} and expression](child_{field}_expression.png)")
    return sections, aggregates


def update_comparison():
    labels = {key: name.split(" - ", 1)[1] for key, name in MODEL_FOLDERS.items()}
    results = []
    for folder in (ROOT / name for name in MODEL_FOLDERS.values()):
        path = folder / "summary.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
    text = "# Comparison across models\n\n"
    if results:
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        x = np.arange(len(results))
        for offset, cohort, label, color in ((-.18, "adults", "FER2013 comparison", "#2166ac"),
                                            (.18, "kids", "Children", "#b84e16")):
            bars = ax.bar(x + offset, [r[cohort]["accuracy"] for r in results], width=.36, label=label, color=color)
            ax.bar_label(bars, fmt=lambda v: f"{v:.1%}", padding=3)
        ax.set_xticks(x, [labels.get(r["model"], r["model"]).replace(" ", "\n", 1)
                         for r in results])
        ax.set(ylim=(0, 1.12), ylabel="Accuracy", title="FER2013 comparison versus children")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
        save(fig, ROOT, "model_comparison.png")
        text += "![Model accuracy comparison](model_comparison.png)\n\n"
        text += table(["Model", "FER2013 accuracy", "Child accuracy", "FER2013 macro F1", "Child macro F1"],
                      [(labels.get(r["model"], r["model"]), f'{r["adults"]["accuracy"]:.2%}', f'{r["kids"]["accuracy"]:.2%}',
                        f'{r["adults"]["macro_f1"]:.4f}', f'{r["kids"]["macro_f1"]:.4f}') for r in results])
        fingerprints = {r["data_fingerprint"] for r in results}
        if len(fingerprints) > 1:
            text += "\n\n**Input images or metadata differ between evaluations. Rerun models on the same inputs before comparing them.**"
    text += "\n\nOnly evaluated models appear. FER2013 images are not age-verified adults. Dataset differences include collection and preprocessing conditions as well as age.\n"
    (ROOT / "comparison.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODEL_FOLDERS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(r"C:\Coding\ML\DataFER\comparison_data"))
    parser.add_argument("--metadata-dir", type=Path, default=Path(r"C:\Coding\ML\DataFER\Raw Child Data"))
    args = parser.parse_args()
    metadata = read_metadata(args.metadata_dir)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    classes = tuple(checkpoint["class_names"])
    if set(classes) != set(CLASSES) or len(classes) != 7:
        raise ValueError("Checkpoint must contain all seven expression names")
    model = model_from_checkpoint(checkpoint)
    model.eval()
    output = ROOT / MODEL_FOLDERS[args.model]
    output.mkdir(exist_ok=True)
    private = output / "local_details"
    private.mkdir(exist_ok=True)
    all_rows = {}
    summaries = {}
    digest = hashlib.sha256()
    figures = []
    for cohort in ("adults", "kids"):
        dataset = ComparisonImages(args.data_dir / cohort, classes)
        rows = []
        with torch.inference_mode():
            for images, labels, indexes in DataLoader(dataset, batch_size=64, shuffle=False):
                predictions = model(images).argmax(1).tolist()
                for label, prediction, index in zip(labels.tolist(), predictions, indexes.tolist()):
                    path, _ = dataset.samples[index]
                    details = metadata.get(path.stem.casefold()) if cohort == "kids" else None
                    row = {"filename": path.name, "actual": label, "predicted": prediction,
                           "correct": label == prediction, "metadata_matched": details is not None}
                    row.update(details or {key: "Unknown" for key in FIELDS})
                    rows.append(row)
                    digest.update(cohort.encode() + path.name.encode() + path.read_bytes())
                    if cohort == "kids":
                        digest.update(json.dumps(details, sort_keys=True).encode())
        all_rows[cohort] = rows
        summary, matrix = score(rows, classes)
        summaries[cohort] = summary
        with (private / f"{cohort}_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
        normalized = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
        picture = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(7), classes, rotation=35, ha="right")
        ax.set_yticks(range(7), classes)
        title = "Children" if cohort == "kids" else "FER2013 comparison"
        ax.set(title=f"{title}: confusion matrix", xlabel="Predicted expression", ylabel="Actual expression")
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{normalized[i,j]:.0%}\n({matrix[i,j]})", ha="center", va="center", fontsize=7,
                        color="white" if normalized[i,j] > .6 else "black")
        fig.colorbar(picture, ax=ax, format=PercentFormatter(1))
        name = f"{cohort}_confusion.png"
        save(fig, output, name)
        figures.append(f"![{title} confusion matrix]({name})")
        print(f"{title}: {summary['images']} images, accuracy {summary['accuracy']:.2%}, macro F1 {summary['macro_f1']:.4f}")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    values = [summaries[c]["accuracy"] for c in ("adults", "kids")]
    bars = ax.bar(["FER2013 comparison", "Children"], values, color=["#2166ac", "#b84e16"])
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in values], padding=4)
    ax.set(ylim=(0, 1.1), ylabel="Accuracy", title=args.model)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, output, "overall_accuracy.png")
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    x = np.arange(7)
    for offset, cohort, label, color in ((-.18, "adults", "FER2013 comparison", "#2166ac"), (.18, "kids", "Children", "#b84e16")):
        ax.bar(x + offset, [r["recall"] for r in summaries[cohort]["classes"]], width=.36, label=label, color=color)
    ax.set_xticks(x, classes, rotation=25)
    ax.set(ylim=(0, 1.08), ylabel="Recall (accuracy within each expression)", title="Performance by expression")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    save(fig, output, "expression_comparison.png")
    sections, aggregates = demographic_report(all_rows["kids"], classes, output)
    matched = sum(r["metadata_matched"] for r in all_rows["kids"])
    participants = len({r["participant"] for r in all_rows["kids"] if r["participant"] != "Unknown"})
    text = f"# {args.model}: FER2013 and child results\n\nCheckpoint: `{args.checkpoint.name}` (saved epoch {checkpoint.get('epoch', 'unknown')}).\n\n"
    text += "![Overall accuracy](overall_accuracy.png)\n\n"
    text += table(["Dataset", "Images", "Accuracy", "Macro F1"],
                  [(c, summaries[c]["images"], f'{summaries[c]["accuracy"]:.2%}', f'{summaries[c]["macro_f1"]:.4f}') for c in ("adults", "kids")])
    text += f"\n\nChild metadata matched {matched}/{len(all_rows['kids'])} images; {participants} known participants. Missing metadata is shown as Unknown. Participants may contribute multiple images, so image counts are not independent participant counts. Small groups can produce unstable percentages. Demographic differences here are descriptive and are not causal evidence.\n\n"
    text += "The folder named adults contains FER2013 comparison images whose ages are not verified. Differences between datasets also include photography, cropping, and collection conditions. Adult demographic breakdowns are unavailable. Macro F1 averages F1 equally across all seven expressions.\n\n## Results by expression\n\n![Expression comparison](expression_comparison.png)\n\n"
    for cohort in ("adults", "kids"):
        text += f"### {cohort}\n\n" + table(["Expression", "Precision", "Recall", "F1", "Images"],
                    [(r["expression"], f'{r["precision"]:.2%}', f'{r["recall"]:.2%}', f'{r["f1"]:.2%}', r["support"]) for r in summaries[cohort]["classes"]]) + "\n\n"
    text += "\n\n".join(figures + sections)
    text += "\n\nDetailed predictions and participant fields are stored only in the Git-excluded local_details folder. No source images are copied into this report folder.\n"
    (output / "README.md").write_text(text, encoding="utf-8")
    summaries.update(model=args.model, checkpoint=args.checkpoint.name,
                     checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                     data_fingerprint=digest.hexdigest(), metadata_matched=matched,
                     participants=participants, demographic_groups=aggregates)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    update_comparison()
    print(f"Report: {output / 'README.md'}")


if __name__ == "__main__":
    main()
