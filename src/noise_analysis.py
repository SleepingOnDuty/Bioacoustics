# noise_analysis.py
# Checks background noise level, dynamic range, low vs bird-band energy, and activity over time.

import librosa
import numpy as np
import pandas as pd


def _band_ratio(power_spec, freqs, low_hz, high_hz):
    total = float(np.sum(power_spec))
    if total <= 1e-18:
        return 0.0
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(mask):
        return 0.0
    return float(np.sum(power_spec[mask, :]) / total)


def analyze_noise(signal, sr, frame_length=2048, hop_length=512, silence_rms_threshold=1e-4, segment_sec=1.0):
    y = signal.astype(np.float32)
    if len(y) == 0:
        raise ValueError("Empty audio signal.")

    if len(y) < frame_length:
        frame_length = max(256, int(2 ** np.floor(np.log2(len(y)))))

    rms_frames = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    overall_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    background_rms_p10 = float(np.percentile(rms_frames, 10))  # quietest 10% approximates background noise
    peak_rms = float(np.max(rms_frames))
    is_silent = overall_rms < silence_rms_threshold

    if is_silent or background_rms_p10 <= 1e-9:
        dynamic_range_db = 0.0
    else:
        dynamic_range_db = float(20 * np.log10(max(peak_rms, background_rms_p10) / background_rms_p10))

    stft_mag = np.abs(librosa.stft(y=y, n_fft=frame_length, hop_length=hop_length))
    power_spec = stft_mag.astype(np.float64) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=frame_length)

    if is_silent:
        low_ratio = 0.0
        bio_ratio = 0.0
        interpretation = (
            "This recording is silent or near-silent. We don't treat silence as disturbance "
            "(it could just be quiet weather, night time, or low mic gain)."
        )
    else:
        low_ratio = _band_ratio(power_spec, freqs, 50.0, 1500.0)
        bio_ratio = _band_ratio(power_spec, freqs, 2000.0, 8000.0)
        if low_ratio > 0.65 and low_ratio > bio_ratio * 2:
            interpretation = (
                "Most energy is in the low 50-1500 Hz range (often wind, traffic, engines, or low calls). "
                "Check the spectrogram to be sure."
            )
        elif bio_ratio > 0.45 and bio_ratio >= low_ratio:
            interpretation = (
                "A lot of energy is in the 2000-8000 Hz range where birds and insects usually call."
            )
        else:
            interpretation = (
                "Sound energy is mixed across both low (50-1500 Hz) and higher (2000-8000 Hz) bands."
            )

    # Break audio into 1-second chunks to plot activity over time
    seg_samples = max(1, int(sr * segment_sec))
    rows = []
    for i, start in enumerate(range(0, len(y), seg_samples)):
        chunk = y[start : start + seg_samples]
        if len(chunk) == 0:
            continue
        chunk_rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
        chunk_db = float(20 * np.log10(max(chunk_rms, 1e-9)))
        rows.append({
            "segment": i + 1,
            "start_sec": round(start / sr, 2),
            "end_sec": round((start + len(chunk)) / sr, 2),
            "rms": round(chunk_rms, 6),
            "level_dbfs": round(chunk_db, 2),
            "is_active": bool(chunk_rms >= max(background_rms_p10 * 1.5, silence_rms_threshold)),
        })

    return {
        "overall_rms": overall_rms,
        "background_rms_p10": background_rms_p10,
        "peak_rms": peak_rms,
        "dynamic_range_db": round(dynamic_range_db, 2),
        "low_freq_ratio_50_1500": round(low_ratio, 4),
        "bio_freq_ratio_2000_8000": round(bio_ratio, 4),
        "is_silent": is_silent,
        "interpretation": interpretation,
        "temporal_activity": pd.DataFrame(rows),
    }
