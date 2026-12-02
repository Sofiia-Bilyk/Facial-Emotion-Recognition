"""Generate figures for the December 1 class-weighted experiment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_runs as plots

pd = plots.pd
plt = plots.plt
OUTPUT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = OUTPUT_DIR.parents[1]
RUN = "200epoch_train_120120261709"
BASELINE = "200epoch_train_113020261642"


def main():
    plots.OUTPUT_DIR = OUTPUT_DIR
    plt.rcParams.update({
        "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.22,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    metrics = pd.read_csv(PROJECT_DIR / "logs" / RUN / "epoch_metrics.csv")
    baseline = pd.read_csv(PROJECT_DIR / "logs" / BASELINE / "epoch_metrics.csv")
    classes_path = PROJECT_DIR / "logs" / RUN / "class_metrics.csv"
    classes = pd.read_csv(classes_path)
    for frame in (metrics, baseline):
        if frame["epoch"].tolist() != list(range(1, 201)):
            raise ValueError("Expected 200 consecutive epochs")
    if len(classes) != 1400 or classes.duplicated(["epoch", "expression"]).any():
        raise ValueError("Expected seven expression rows per epoch")
    counts = classes.groupby("epoch")["expression"].nunique()
    if counts.index.tolist() != list(range(1, 201)) or not counts.eq(7).all():
        raise ValueError("Missing expression metrics")

    shared_save = plots.save

    def save_with_loss_labels(fig, filename):
        if filename == "01_learning_curves.png":
            ax = fig.axes[0]
            ax.lines[0].set_label("Training (class-weighted)")
            ax.lines[1].set_label("Validation (unweighted)")
            ax.legend(loc="upper right")
            annotation = fig.axes[2].texts[0]
            annotation.set_position((-8, 9))
            annotation.set_ha("right")
        shared_save(fig, filename)

    plots.save = save_with_loss_labels
    plots.plot_learning_curves(metrics)
    plots.plot_class_recall(classes_path)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, layout="constrained")
    for ax, metric, label in zip(axes, ("val_accuracy", "val_macro_f1"),
                                 ("Validation accuracy", "Validation macro F1")):
        for frame, name, color in (
            (baseline, "Augmentation only", plots.BLUE),
            (metrics, "Augmentation + class weights", plots.ORANGE),
        ):
            ax.plot(frame["epoch"], frame[metric], color=color, label=name, alpha=0.85)
            selected = frame.loc[frame["val_macro_f1"].idxmax()]
            ax.scatter(selected["epoch"], selected[metric], color=color, s=45, zorder=3)
        ax.set_ylabel(label)
        ax.legend(loc="lower right")
    axes[0].yaxis.set_major_formatter(plots.PercentFormatter(1))
    axes[0].set_title("Augmentation versus augmentation + class weights · 200 epochs")
    axes[1].set_xlabel("Epoch")
    plots.save(fig, "02_baseline_comparison.png")

    summary = []
    for frame, name in ((baseline, "Augmentation only"), (metrics, "Augmentation + class weights")):
        best = frame.loc[frame["val_macro_f1"].idxmax()]
        summary.append({
            "run": name, "selected_epoch": int(best["epoch"]),
            "best_macro_f1": best["val_macro_f1"],
            "selected_accuracy": best["val_accuracy"],
            "final_macro_f1": frame.iloc[-1]["val_macro_f1"],
            "final_train_accuracy": frame.iloc[-1]["train_accuracy"],
            "hours": frame["elapsed_seconds"].sum() / 3600,
        })
    pd.DataFrame(summary).to_csv(OUTPUT_DIR / "comparison_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    best_epoch = int(metrics.loc[metrics["val_macro_f1"].idxmax(), "epoch"])
    print(classes.loc[classes["epoch"] == best_epoch].to_string(index=False))


if __name__ == "__main__":
    main()


