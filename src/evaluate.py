"""Threshold-aware metrics and figures for final holdout evaluation."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, auc, average_precision_score, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)


def metrics(target, probability, threshold=0.5):
    prediction = probability >= threshold
    precision, recall, _ = precision_recall_curve(target, probability)
    return {
        "accuracy": accuracy_score(target, prediction),
        "precision": precision_score(target, prediction, zero_division=0),
        "recall": recall_score(target, prediction),
        "f1": f1_score(target, prediction),
        "roc_auc": roc_auc_score(target, probability),
        "pr_auc": auc(recall, precision),
        "average_precision": average_precision_score(target, probability),
    }


def save_figures(target, predictions, scores, directory):
    directory.mkdir(parents=True, exist_ok=True)
    curves = [
        ("roc", RocCurveDisplay, lambda axis: axis.plot([0, 1], [0, 1], "--")),
        ("precision_recall", PrecisionRecallDisplay,
         lambda axis: axis.axhline(target.mean(), linestyle="--")),
    ]
    for name, display, reference in curves:
        figure, axis = plt.subplots(figsize=(8, 6))
        for label, (probability, _) in predictions.items():
            display.from_predictions(target, probability, name=label, ax=axis)
        reference(axis)
        figure.savefig(directory / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(figure)
    for label, (probability, threshold) in predictions.items():
        display = ConfusionMatrixDisplay.from_predictions(
            target, probability >= threshold, display_labels=["No churn", "Churn"],
            colorbar=False, cmap="Blues",
        )
        display.ax_.set_title(label)
        display.figure_.savefig(
            directory / f"confusion_{label.lower().replace(' ', '_')}.png",
            dpi=140, bbox_inches="tight",
        )
        plt.close(display.figure_)
    axis = scores.set_index("model")[["recall", "precision", "f1", "roc_auc"]].plot.barh(
        figsize=(9, 6), xlim=(0, 1),
    )
    axis.figure.savefig(directory / "comparison.png", dpi=140, bbox_inches="tight")
    plt.close(axis.figure)

