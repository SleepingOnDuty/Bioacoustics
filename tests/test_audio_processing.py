# Quick tests for loading audio, silence check, features, and plots.

import matplotlib.pyplot as plt
import numpy as np
import pytest
import soundfile as sf

from src.audio_processing import load_audio, plot_mel_spectrogram, plot_waveform, validate_audio_array
from src.feature_extraction import extract_features, get_feature_names


@pytest.fixture
def sine_wav(tmp_path):
    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    y = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path = tmp_path / "sine_440.wav"
    sf.write(path, y, sr)
    return path, sr


@pytest.fixture
def silent_wav(tmp_path):
    sr = 22050
    y = np.zeros(sr * 2, dtype=np.float32)
    path = tmp_path / "silent.wav"
    sf.write(path, y, sr)
    return path, sr


def test_load_audio_keeps_rms(sine_wav):
    path, sr = sine_wav
    audio = load_audio(path, target_sr=sr, normalize=False)
    assert not audio["is_silent"]
    assert audio["normalized"] is False
    assert abs(audio["duration_sec"] - 2.0) < 0.05
    expected_rms = 0.25 / np.sqrt(2)
    assert abs(audio["rms_overall"] - expected_rms) < 0.01


def test_load_audio_normalize(sine_wav):
    path, sr = sine_wav
    audio = load_audio(path, target_sr=sr, normalize=True)
    assert audio["normalized"] is True
    assert abs(audio["peak_amplitude"] - 1.0) < 1e-3


def test_load_audio_silence_flag(silent_wav):
    path, sr = silent_wav
    audio = load_audio(path, target_sr=sr, normalize=False)
    assert audio["is_silent"] is True
    assert any("silent" in w.lower() for w in audio["warnings"])


def test_validate_audio_nan():
    bad = np.array([0.0, np.nan, 0.1], dtype=np.float32)
    with pytest.raises(ValueError):
        validate_audio_array(bad, 22050)


def test_extract_features_keys(sine_wav):
    path, sr = sine_wav
    audio = load_audio(path, target_sr=sr)
    feats = extract_features(audio["signal"], audio["sample_rate"])
    assert list(feats.keys()) == get_feature_names(13)
    assert all(np.isfinite(v) for v in feats.values())


def test_plots_work(sine_wav):
    path, sr = sine_wav
    audio = load_audio(path, target_sr=sr)
    fig_w = plot_waveform(audio["signal"], audio["sample_rate"])
    fig_m = plot_mel_spectrogram(audio["signal"], audio["sample_rate"])
    assert len(fig_w.axes) >= 1
    assert len(fig_m.axes) >= 1
    plt.close(fig_w)
    plt.close(fig_m)
