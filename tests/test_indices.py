# Tests for acoustic indices (ADI, AEI, BI), noise analysis, and biodiversity math.

import numpy as np
import pandas as pd

from src.acoustic_indices import (
    acoustic_diversity_index,
    acoustic_evenness_index,
    bioacoustic_index,
    compute_all_indices,
)
from src.biodiversity_analysis import compute_biodiversity_metrics
from src.noise_analysis import analyze_noise


def test_indices_on_silence():
    sr = 22050
    y = np.zeros(sr * 2, dtype=np.float32)
    res = compute_all_indices(y, sr)
    assert res["is_silent"] is True
    assert res["ADI"] == 0.0
    assert res["AEI"] == 0.0
    assert res["BI"] == 0.0


def test_adi_higher_for_noise_than_tone():
    sr = 22050
    rng = np.random.default_rng(42)
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    tone = (0.2 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    noise = (0.2 * rng.standard_normal(sr * 2)).astype(np.float32)

    assert acoustic_diversity_index(noise, sr) > acoustic_diversity_index(tone, sr)
    aei = acoustic_evenness_index(tone, sr)
    assert 0.0 <= aei <= 1.0


def test_bi_higher_in_bird_band():
    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    low = (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    mid = (0.2 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32)
    assert bioacoustic_index(mid, sr) > bioacoustic_index(low, sr)


def test_noise_silence_safe():
    sr = 22050
    y = np.zeros(sr * 3, dtype=np.float32)
    res = analyze_noise(y, sr)
    assert res["is_silent"] is True
    assert res["low_freq_ratio_50_1500"] == 0.0
    assert res["bio_freq_ratio_2000_8000"] == 0.0
    assert "silent" in res["interpretation"].lower()
    assert len(res["temporal_activity"]) == 3


def test_noise_band_ratios():
    sr = 22050
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    low = (0.3 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
    high = (0.3 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32)

    assert analyze_noise(low, sr)["low_freq_ratio_50_1500"] > 0.8
    assert analyze_noise(high, sr)["bio_freq_ratio_2000_8000"] > 0.8


def test_biodiversity_shannon():
    df = pd.DataFrame({"common_name": ["Robin", "Robin", "Sparrow", "Sparrow"]})
    bio = compute_biodiversity_metrics(df)
    assert bio["species_richness"] == 2
    assert bio["total_detections"] == 4
    assert abs(bio["shannon_diversity_H"] - np.log(2)) < 1e-3
    assert abs(bio["shannon_evenness_J"] - 1.0) < 1e-3
