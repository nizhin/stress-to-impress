import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks  # ECG wave processing

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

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


def main():
    ds = StressDataset(everything_df)

    STAI_STRESS_THRESHOLD = 36
    X = extract_ecg_features(ds.ecgs, fs=250)
    y = ds.stress_scores.numpy().astype(np.float32)

    is_stressed = (y > STAI_STRESS_THRESHOLD).astype(np.int64)
    groups = everything_df['username']

    print(f"Total samples: {len(y)}\n")

    linreg_maes = []
    linreg_rmses = []
    linreg_r2s = []
    linreg_preds = np.zeros(len(y), dtype=np.float32)

    cv = StratifiedGroupKFold(n_splits=4)
    for i, (train_indices, test_indices) in enumerate(cv.split(X, is_stressed, groups)):
        ### Linear Regression ###
        model = make_pipeline(
            StandardScaler(),
            LinearRegression(),
        )
        X_train, y_train = X[train_indices], y[train_indices]
        model.fit(X_train, y_train)

        X_test, y_test = X[test_indices], y[test_indices]
        preds = model.predict(X_test)
        linreg_maes.append(mean_absolute_error(y_test, preds))
        linreg_rmses.append(root_mean_squared_error(y_test, preds))
        linreg_r2s.append(r2_score(y_test, preds))
        linreg_preds[test_indices] = preds

    results = {
        'Linear Regression': (linreg_maes, linreg_rmses, linreg_r2s),
    }
    table = pd.DataFrame({
        name: {
            'MAE': f'{np.mean(maes):.3f} ± {np.std(maes):.3f}',
            'RMSE': f'{np.mean(rmses):.3f} ± {np.std(rmses):.3f}',
            'R^2': f'{np.mean(r2s):.3f} ± {np.std(r2s):.3f}',
        }
        for name, (maes, rmses, r2s) in results.items()
    }).T
    print("ECG-ONLY LINEAR REGRESSION:")
    print(table)

    # Plot Predicted vs. Actual and Residuals vs. Predicted
    residuals = y - linreg_preds
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    min_val = min(y.min(), linreg_preds.min()) - 2
    max_val = max(y.max(), linreg_preds.max()) + 2

    axes[0].scatter(y, linreg_preds, alpha=0.8)
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1, label="Perfect Pred")
    axes[0].set_title(f"Predicted vs. Actual\n(RMSE={np.mean(linreg_rmses):.2f}, MAE={np.mean(linreg_maes):.2f}, R^2={np.mean(linreg_r2s):.2f})")
    axes[0].set_xlabel("Actual STAI-S Score")
    axes[0].set_ylabel("Predicted STAI-S Score")
    axes[0].legend()

    axes[1].scatter(linreg_preds, residuals, alpha=0.8)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title("Residuals vs. Predicted")
    axes[1].set_xlabel("Predicted STAI-S Score")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.suptitle("Linear Regression")
    plt.tight_layout()
    plt.savefig("ecg_classical_regression_eval.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()