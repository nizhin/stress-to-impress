import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import StressDataset
from processing import everything_df


def main():
    ds = StressDataset(everything_df)

    STAI_STRESS_THRESHOLD = 36

    X = np.column_stack([ds.age.numpy(), ds.is_male.numpy()]).astype(np.float32)
    y = (ds.stress_scores.numpy() > STAI_STRESS_THRESHOLD).astype(np.int64)
    groups = everything_df['username']

    print(f"Total samples: {len(y)} (Stress rate: {y.mean()*100:.1f}%)\n")

    logreg_accs = []
    logreg_precs = []
    logreg_recalls = []
    logreg_f1s = []
    logreg_aurocs = []
    logreg_auprcs = []
    logreg_oof_preds = np.zeros(len(y), dtype=np.int64)
    logreg_oof_probs = np.zeros(len(y), dtype=np.float32)

    knn_accs = []
    knn_precs = []
    knn_recalls = []
    knn_f1s = []
    knn_aurocs = []
    knn_auprcs = []
    knn_oof_preds = np.zeros(len(y), dtype=np.int64)
    knn_oof_probs = np.zeros(len(y), dtype=np.float32)

    rf_accs = []
    rf_precs = []
    rf_recalls = []
    rf_f1s = []
    rf_aurocs = []
    rf_auprcs = []
    rf_oof_preds = np.zeros(len(y), dtype=np.int64)
    rf_oof_probs = np.zeros(len(y), dtype=np.float32)

    cv = StratifiedGroupKFold(n_splits=4)
    for i, (train_indices, test_indices) in enumerate(cv.split(X, y, groups)):
        X_train, y_train = X[train_indices], y[train_indices]
        X_test, y_test = X[test_indices], y[test_indices]

        ### Logistic Regression ###
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(random_state=5526),
        )
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)
        logreg_accs.append(accuracy_score(y_test, preds))
        logreg_precs.append(precision_score(y_test, preds, zero_division=0))
        logreg_recalls.append(recall_score(y_test, preds, zero_division=0))
        logreg_f1s.append(f1_score(y_test, preds, zero_division=0))
        logreg_aurocs.append(roc_auc_score(y_test, scores))
        logreg_auprcs.append(average_precision_score(y_test, scores))
        logreg_oof_preds[test_indices] = preds
        logreg_oof_probs[test_indices] = scores

        ### KNN (k=5) ###
        model = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5),
        )
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)
        knn_accs.append(accuracy_score(y_test, preds))
        knn_precs.append(precision_score(y_test, preds, zero_division=0))
        knn_recalls.append(recall_score(y_test, preds, zero_division=0))
        knn_f1s.append(f1_score(y_test, preds, zero_division=0))
        knn_aurocs.append(roc_auc_score(y_test, scores))
        knn_auprcs.append(average_precision_score(y_test, scores))
        knn_oof_preds[test_indices] = preds
        knn_oof_probs[test_indices] = scores

        ### Random Forest ###
        model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=5526)
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)
        rf_accs.append(accuracy_score(y_test, preds))
        rf_precs.append(precision_score(y_test, preds, zero_division=0))
        rf_recalls.append(recall_score(y_test, preds, zero_division=0))
        rf_f1s.append(f1_score(y_test, preds, zero_division=0))
        rf_aurocs.append(roc_auc_score(y_test, scores))
        rf_auprcs.append(average_precision_score(y_test, scores))
        rf_oof_preds[test_indices] = preds
        rf_oof_probs[test_indices] = scores

    results = {
        'Logistic Regression': (logreg_accs, logreg_precs, logreg_recalls, logreg_f1s, logreg_aurocs, logreg_auprcs),
        'KNN (k=5)': (knn_accs, knn_precs, knn_recalls, knn_f1s, knn_aurocs, knn_auprcs),
        'Random Forest': (rf_accs, rf_precs, rf_recalls, rf_f1s, rf_aurocs, rf_auprcs),
    }
    table = pd.DataFrame({
        name: {
            'Accuracy': f'{np.mean(accs):.3f} ± {np.std(accs):.3f}',
            'Precision': f'{np.mean(precs):.3f} ± {np.std(precs):.3f}',
            'Recall': f'{np.mean(recalls):.3f} ± {np.std(recalls):.3f}',
            'F1': f'{np.mean(f1s):.3f} ± {np.std(f1s):.3f}',
            'AUROC': f'{np.mean(aurocs):.3f} ± {np.std(aurocs):.3f}',
            'AUPRC': f'{np.mean(auprcs):.3f} ± {np.std(auprcs):.3f}',
        }
        for name, (accs, precs, recalls, f1s, aurocs, auprcs) in results.items()
    }).T
    print("DEMOGRAPHICS-ONLY BINARY CLASSIFICATION:")
    print(table)

    predictions = {
        'Logistic Regression': (logreg_oof_preds, logreg_oof_probs),
        'KNN (k=5)': (knn_oof_preds, knn_oof_probs),
        'Random Forest': (rf_oof_preds, rf_oof_probs),
    }

    # Plot confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, (y_pred, _)) in zip(axes, predictions.items()):
        cm = confusion_matrix(y, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Low (<=36)", "High (>36)"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(name)

    plt.suptitle("Confusion Matrices")
    plt.tight_layout()
    plt.savefig("demo_classical_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Plot ROC & PR curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (_, y_prob) in predictions.items():
        fpr, tpr, _ = roc_curve(y, y_prob)
        roc_auc = roc_auc_score(y, y_prob)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.2f})")

        prec, rec, _ = precision_recall_curve(y, y_prob)
        pr_auc = average_precision_score(y, y_prob)
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (AP = {pr_auc:.2f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    baseline_rate = float(y.mean())  # stress rate in sample
    axes[1].axhline(baseline_rate, color="black", linestyle="--", linewidth=1, label=f"Baseline ({baseline_rate:.2f})")
    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("demo_classical_roc_pr_curves.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()