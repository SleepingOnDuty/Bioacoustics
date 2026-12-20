# feature_extraction.py
# Pulls useful numbers (features) out of an audio clip so our ML models can learn from them.

import librosa
import numpy as np


def extract_features(signal, sr, n_mfcc=13, n_mels=64, n_fft=2048, hop_length=512):
    y = signal.astype(np.float32)
    if len(y) == 0:
        raise ValueError("Cannot extract features from an empty signal.")

    # Make sure n_fft isn't bigger than a very short audio clip
    if len(y) < n_fft:
        n_fft = max(256, int(2 ** np.floor(np.log2(len(y)))))

    # Basic time and frequency features
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, roll_percent=0.85
    )[0]

    # Mel spectrogram summary in dB
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length, fmax=sr / 2
    )
    max_mel = float(np.max(mel))
    if max_mel <= 1e-12:
        mel_db = np.full_like(mel, -80.0, dtype=np.float32)
    else:
        mel_db = librosa.power_to_db(mel, ref=max_mel)

    # 13 MFCCs capture the "shape" / texture of the sound
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)

    features = {
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "zcr_mean": float(np.mean(zcr)),
        "zcr_std": float(np.std(zcr)),
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_centroid_std": float(np.std(centroid)),
        "spectral_bandwidth_mean": float(np.mean(bandwidth)),
        "spectral_bandwidth_std": float(np.std(bandwidth)),
        "spectral_rolloff_mean": float(np.mean(rolloff)),
        "spectral_rolloff_std": float(np.std(rolloff)),
        "mel_db_mean": float(np.mean(mel_db)),
        "mel_db_std": float(np.std(mel_db)),
        "mel_db_max": float(np.max(mel_db)),
        "mel_db_min": float(np.min(mel_db)),
    }

    for i in range(n_mfcc):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfccs[i]))
        features[f"mfcc_{i + 1}_std"] = float(np.std(mfccs[i]))

    return features


def get_feature_names(n_mfcc=13):
    names = [
        "rms_mean", "rms_std",
        "zcr_mean", "zcr_std",
        "spectral_centroid_mean", "spectral_centroid_std",
        "spectral_bandwidth_mean", "spectral_bandwidth_std",
        "spectral_rolloff_mean", "spectral_rolloff_std",
        "mel_db_mean", "mel_db_std", "mel_db_max", "mel_db_min",
    ]
    for i in range(n_mfcc):
        names.append(f"mfcc_{i + 1}_mean")
        names.append(f"mfcc_{i + 1}_std")
    return names
