import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve,
                              precision_recall_curve, average_precision_score,
                              ConfusionMatrixDisplay)

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reports')

def evaluate(models: dict, X_test, y_test):
    os.makedirs(REPORTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, len(models), figsize=(6*len(models), 5))
    if len(models) == 1:
        axes = [axes]

    results = {}
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        auc_roc = roc_auc_score(y_test, y_prob)
        auc_pr  = average_precision_score(y_test, y_prob)

        print(f"\n{'='*40}")
        print(f"{name}")
        print(f"AUC-ROC: {auc_roc:.4f} | AUC-PR: {auc_pr:.4f}")
        print(classification_report(y_test, y_pred,
                                    target_names=['Legit','Fraud']))

        results[name] = {'auc_roc': auc_roc, 'auc_pr': auc_pr,
                         'y_prob': y_prob}

        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred,
            display_labels=['Legit', 'Fraud'],
            ax=ax, colorbar=False
        )
        ax.set_title(f"{name}\nAUC-PR: {auc_pr:.3f}")

    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, 'confusion_matrices.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    # PR curves
    plt.figure(figsize=(8, 5))
    for name, res in results.items():
        prec, rec, _ = precision_recall_curve(y_test, res['y_prob'])
        plt.plot(rec, prec, label=f"{name} (AP={res['auc_pr']:.3f})")
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(REPORTS_DIR, 'pr_curves.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    # ROC curves
    plt.figure(figsize=(8, 5))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        plt.plot(fpr, tpr, label=f"{name} (AUC={res['auc_roc']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(REPORTS_DIR, 'roc_curves.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    print("\nAll plots saved to reports/")
    return results  # ← moved to the very end