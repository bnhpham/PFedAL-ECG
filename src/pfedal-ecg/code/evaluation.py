"""Metrics and plots."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

# results of the paper in % (tables 3, 4, 5): Pp, Se, F1 per class and the accuracy
PAPER = {
    "mitdb": {"N": (99.17, 99.87, 99.52), "S": (96.10, 90.94, 93.45), "V": (97.33, 94.68, 95.99), "F": (84.62, 57.59, 68.54), "accuracy": 98.87},
    "incartdb": {"N": (99.51, 99.88, 99.69), "S": (89.73, 89.92, 89.82), "V": (99.16, 96.88, 98.01), "F": (55.32, 24.53, 33.99), "accuracy": 99.34},
    "svdb": {"N": (98.16, 99.53, 98.84), "S": (89.17, 77.08, 82.69), "V": (89.04, 83.75, 86.31), "accuracy": 97.18},
}


def evaluate(y, probs, classes):
    """Returns a table with one row per class, a dict with the overall scores and the confusion matrix (all in %)."""
    ids, predictions = range(len(classes)), probs.argmax(1)
    
    pp, se, f1, beats = precision_recall_fscore_support(y, predictions, labels=ids, zero_division=0)
    
    rows = []
    for k in ids:
        is_class = y == k
        possible = 0 < is_class.sum() < len(y)               # AUROC and AUPRC need beats inside and outside the class
        rows.append({"Pp": pp[k], "Se": se[k], "F1": f1[k],
                     "AUROC": roc_auc_score(is_class, probs[:, k]) if possible else np.nan,
                     "AUPRC": average_precision_score(is_class, probs[:, k]) if possible else np.nan,
                     "AUPRC_random": is_class.mean()})
    
    per_class = pd.DataFrame(rows, index=classes) * 100
    overall = {"accuracy": 100 * float((predictions == y).mean()),
               "macro_F1": float(per_class["F1"].mean()),
               "macro_AUROC": float(per_class["AUROC"].mean()),
               "macro_AUPRC": float(per_class["AUPRC"].mean())}
    
    return per_class.assign(beats=beats), overall, confusion_matrix(y, predictions, labels=ids)


def compare_with_paper(per_class, overall, client_db):
    paper = PAPER[client_db]
    table = per_class[["Pp", "Se", "F1"]].copy()
    table[["Pp_paper", "Se_paper", "F1_paper"]] = [paper[c] for c in per_class.index]
    print(table.round(2).to_string())
    print(f"accuracy: {overall['accuracy']:.2f} (paper: {paper['accuracy']})")


def plot_confusion_matrix(cm, classes, path):
    percent = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{percent[i, j]:.1f}%", ha="center", va="center", color="white" if percent[i, j] > 50 else "black")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="predicted class", ylabel="true class", title="Confusion matrix (% of the true class)")
    save(fig, path)


def plot_clients(records, before, after, path):
    fig, ax = plt.subplots(figsize=(max(8, len(records) * 0.5), 4))
    x = np.arange(len(records))
    ax.bar(x - 0.2, before, width=0.4, color="lightgrey", label="pre-trained model (round 0)")
    ax.bar(x + 0.2, after, width=0.4, color="#1f77b4", label="personalized model")
    ax.set_xticks(x, records, rotation=90)
    ax.set(xlabel="client (recording)", ylabel="accuracy (%)", title="Test accuracy per client", ylim=(max(0, min(*before, *after) - 5), 100.5))
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.25), ncol=2, frameon=False)
    save(fig, path)


def plot_rounds(history, path):
    mean = 100 * history.groupby("round")["accuracy"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(mean.index, mean, "o-")
    ax.set(xlabel="communication round (0 = pre-trained model)", ylabel="average client accuracy (%)", title="Progress over the rounds (test data, only for information)")
    ax.grid(alpha=0.3)
    save(fig, path)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
