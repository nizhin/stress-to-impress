import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks # ECG wave processing

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from processing import train_ds, test_ds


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


def run_ecg_regression(X_train, y_train, X_test, y_test):
    """Fits Linear Regression on ECG features"""
    reg_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])
    reg_pipe.fit(X_train, y_train)
    y_pred = reg_pipe.predict(X_test)
    residuals = y_test - y_pred

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    print("ECG-ONLY REGRESSION:")
    print(f"\tLinear Regression   RMSE: {rmse:.3f}    MAE: {mae:.3f}    R^2: {r2:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    min_val = min(y_test.min(), y_pred.min()) - 2
    max_val = max(y_test.max(), y_pred.max()) + 2

    axes[0].scatter(y_test, y_pred, alpha=0.8)
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1, label="Perfect Pred")
    axes[0].set_title(f"Predicted vs. Actual\n(RMSE={rmse:.2f}, MAE={mae:.2f}, R^2={r2:.2f})")
    axes[0].set_xlabel("Actual STAI-S Score")
    axes[0].set_ylabel("Predicted STAI-S Score")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, alpha=0.8)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title("Residuals vs. Predicted")
    axes[1].set_xlabel("Predicted STAI-S Score")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.suptitle("Linear Regression")
    plt.tight_layout()
    plt.savefig("ecg_classical_regression_eval.png", dpi=300)
    plt.show()

    return reg_pipe, {"Model": "Linear Regression (ECG)", "RMSE": rmse, "MAE": mae, "R2": r2}


if __name__ == "__main__":
    X_train = extract_ecg_features(train_ds.ecgs, fs=250)
    X_test = extract_ecg_features(test_ds.ecgs, fs=250)

    y_train = train_ds.stress_scores.numpy().astype(np.float32)
    y_test = test_ds.stress_scores.numpy().astype(np.float32)

    print(f"Train samples: {len(y_train)}")
    print(f"Test samples: {len(y_test)}\n")
    run_ecg_regression(X_train, y_train, X_test, y_test)