import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks # ECG wave processing

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, precision_recall_curve

from dataset import StressDataset
from processing import everything_df


def extract_ecg_features(ecgs_tensor, fs=250):
    """Extracts HR, HRV, and basic stat features from each 30-second ECG waveform"""
    ecgs = ecgs_tensor.numpy()
    feature_rows = []

    b, a = butter(3, [0.5 / (0.5 * fs), 40.0 / (0.5 * fs)], btype="band") # Butterworth bandpass filter, retains middle band of wave

    for wf in ecgs:
        wf_z = (wf - np.mean(wf)) / (np.std(wf) + 0.00000001) # z-score norm
        wf_filt = filtfilt(b, a, wf_z)

        peaks, _ = find_peaks(wf_filt, distance=int(0.4 * fs), prominence=0.8) # detect local maxima, R-peaks

        if len(peaks) >= 3:
            rr_ms = np.diff(peaks) / fs * 1000.0    # RR = time between R-peaks
            diff_rr = np.diff(rr_ms)

            mean_hr = float(60000.0 / np.mean(rr_ms))               # mean HR
            sdnn = float(np.std(rr_ms, ddof=1))                     # sample SD
            rmssd = float(np.sqrt(np.mean(diff_rr ** 2)))           # root mean square of differences between RR ints
            pnn50 = float(np.mean(np.abs(diff_rr) > 50.0) * 100.0)  # % RR ints differ by > 50ms
        else:
            mean_hr, sdnn, rmssd, pnn50 = 0.0, 0.0, 0.0, 0.0

        wf_iqr = float(np.percentile(wf_filt, 75) - np.percentile(wf_filt, 25))     # IQR of wave amplitude
        wf_energy = float(np.mean(wf_filt ** 2))    # mean squared wave amplitude

        feature_rows.append([mean_hr, sdnn, rmssd, pnn50, wf_iqr, wf_energy])

    return np.array(feature_rows, dtype=np.float32)


def run_ecg_classification(X_train, y_train, X_test, y_test):
    """Fits Logistic Regression, KNN, and Random Forest on ECG features"""
    classifiers = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=5526)),
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=5526),
    }


    metrics = []
    predictions = {}

    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        predictions[name] = (y_pred, y_prob)
        metrics.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
            "PR-AUC": average_precision_score(y_test, y_prob),
        })

    df_metrics = pd.DataFrame(metrics)
    print("ECG-ONLY BINARY CLASSIFICATION:")
    print(df_metrics.round(3).to_string(index=False))


    # Plot confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, (y_pred, _)) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Low (<36)", "High (>=36)"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(name)

    plt.suptitle("Confusion Matrices")
    plt.tight_layout()
    plt.savefig("ecg_classical_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.show()


    # Plot ROC & PR curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for (name, (_, y_prob)) in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.2f})")

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (AP = {pr_auc:.2f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    baseline_rate = float(y_test.mean()) # stress rate in sample
    axes[1].axhline(baseline_rate, color="black", linestyle="--", linewidth=1, label=f"Baseline ({baseline_rate:.2f})")
    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("ecg_classical_roc_pr_curves.png", dpi=300)
    plt.show()

    return classifiers, df_metrics



def main():
    ds = StressDataset(everything_df)

    STAI_STRESS_THRESHOLD = 36
    X = extract_ecg_features(ds.ecgs, fs=250)
    y = (ds.stress_scores.numpy() > STAI_STRESS_THRESHOLD).astype(np.int64)
    groups = everything_df['username']

    print(f"Total samples: {len(y)} (Stress rate: {y.mean() * 100:.1f}%)\n")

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
            'ROC-AUC': f'{np.mean(aurocs):.3f} ± {np.std(aurocs):.3f}',
            'PR-AUC': f'{np.mean(auprcs):.3f} ± {np.std(auprcs):.3f}',
        }
        for name, (accs, precs, recalls, f1s, aurocs, auprcs) in results.items()
    }).T
    print("ECG-ONLY BINARY CLASSIFICATION:")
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
    plt.savefig("ecg_classical_confusion_matrices.png", dpi=300, bbox_inches="tight")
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
    plt.savefig("ecg_classical_roc_pr_curves.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()