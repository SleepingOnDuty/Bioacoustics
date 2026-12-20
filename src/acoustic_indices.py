# acoustic_indices.py
# Calculates 3 common ecoacoustic indices:
#   - ADI (Acoustic Diversity Index): how spread out the sound is across frequency bands
#   - AEI (Acoustic Evenness Index): Gini inequality of energy across frequency bands
#   - BI  (Bioacoustic Index): total sound activity between 2 kHz and 8 kHz (bird range)
#
# Note: broadband noise like heavy rain or wind can also raise ADI/BI,
# and silence returns 0.0 so it doesn't get confused with real activity.

import librosa
import numpy as np


def _get_spectrogram_db(signal, sr, n_fft=1024, hop_length=512):
    y = signal.astype(np.float32)
    if len(y) == 0:
        raise ValueError("Empty audio signal.")
    if len(y) < n_fft:
        n_fft = max(256, int(2 ** np.floor(np.log2(len(y)))))

    mag = np.abs(librosa.stft(y=y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    max_mag = float(np.max(mag))

    if max_mag <= 1e-9:
        return freqs, np.full_like(mag, -120.0, dtype=np.float32), True

    s_db = librosa.amplitude_to_db(mag, ref=max_mag)
    return freqs, s_db, False


def _band_proportions(freqs, s_db, max_freq_hz=10000.0, freq_step_hz=1000.0, db_threshold=-50.0):
    # Split frequencies into 1 kHz bins and check what fraction is louder than -50 dB
    upper = min(max_freq_hz, float(freqs[-1]))
    edges = np.arange(0.0, upper + 1e-6, freq_step_hz)
    if len(edges) < 2:
        edges = np.array([0.0, upper])

    props = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (freqs >= lo) & (freqs < hi)
        if np.any(mask):
            props.append(float(np.mean(s_db[mask, :] > db_threshold)))
        else:
            props.append(0.0)
    return np.array(props, dtype=np.float64)


def acoustic_diversity_index(signal, sr, max_freq_hz=10000.0, freq_step_hz=1000.0, db_threshold=-50.0):
    # Shannon entropy over active frequency bands: ADI = -sum(p_i * ln(p_i))
    freqs, s_db, is_silent = _get_spectrogram_db(signal, sr)
    if is_silent:
        return 0.0

    raw = _band_proportions(freqs, s_db, max_freq_hz, freq_step_hz, db_threshold)
    total = float(np.sum(raw))
    if total <= 0:
        return 0.0

    p = raw / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _gini(values):
    # Simple Gini formula: 0 means perfectly equal, 1 means dominated by one band
    v = np.sort(values)
    if len(v) == 0 or np.sum(v) == 0:
        return 0.0
    n = len(v)
    index = np.arange(1, n + 1)
    return float(np.sum((2 * index - n - 1) * v) / (n * np.sum(v)))


def acoustic_evenness_index(signal, sr, max_freq_hz=10000.0, freq_step_hz=1000.0, db_threshold=-50.0):
    freqs, s_db, is_silent = _get_spectrogram_db(signal, sr)
    if is_silent:
        return 0.0
    raw = _band_proportions(freqs, s_db, max_freq_hz, freq_step_hz, db_threshold)
    if np.sum(raw) <= 0:
        return 0.0
    return _gini(raw)


def bioacoustic_index(signal, sr, min_freq_hz=2000.0, max_freq_hz=8000.0):
    # Area under the average dB curve in the 2-8 kHz range (Boelman et al., 2007)
    freqs, s_db, is_silent = _get_spectrogram_db(signal, sr)
    if is_silent:
        return 0.0

    upper = min(max_freq_hz, float(freqs[-1]))
    mask = (freqs >= min_freq_hz) & (freqs <= upper)
    if np.sum(mask) < 2:
        return 0.0

    mean_db = np.mean(s_db[mask, :], axis=1)
    rel_db = np.maximum(mean_db - np.min(mean_db), 0.0)
    bin_width_khz = float(freqs[1] - freqs[0]) / 1000.0
    return float(np.sum(rel_db) * bin_width_khz)


def compute_all_indices(signal, sr):
    rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2))) if len(signal) else 0.0
    return {
        "ADI": round(acoustic_diversity_index(signal, sr), 4),
        "AEI": round(acoustic_evenness_index(signal, sr), 4),
        "BI": round(bioacoustic_index(signal, sr), 4),
        "is_silent": rms < 1e-4,
    }
