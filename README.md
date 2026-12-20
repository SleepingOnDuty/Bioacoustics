Bioacoustics (CBSE Class 11 AI — Code 843)

A modular, scientifically grounded Bioacoustics dashboard built in Python and Streamlit on Windows PowerShell. Aligned with UN SDG 15: Life on Land.

Architecture

1. Layer 1 — Signal Processing & Ecoacoustic Indices
   - `src/audio_processing.py`: WAV/MP3 loading, resampling, mono conversion, optional peak normalization (`False` by default to preserve RMS), corruption/duration checks, silence flagging, Matplotlib waveform & Mel spectrogram plots.
   - `src/feature_extraction.py`: RMS, ZCR, spectral centroid/bandwidth/rolloff, Mel dB summary, and 13 MFCCs (mean & std).
   - `src/acoustic_indices.py`: Acoustic Diversity Index (ADI), Acoustic Evenness Index (AEI), and Bioacoustic Index (BI).
   - `src/noise_analysis.py`: Background RMS (10th percentile), dynamic range, 50–1500 Hz vs 2000–8000 Hz energy ratios, temporal activity DataFrame, and silence-safe interpretation.

2. **Layer 2 — Pretrained Bird Detection & Biodiversity**
   - `src/bird_detection.py`: Pretrained **BirdNET** wrapper via `birdnetlib` (strictly separate from custom ML training), confidence threshold filtering, timestamps, empty-result handling, CSV/JSON export.
   - `src/biodiversity_analysis.py`: Species richness ($S$), Shannon Diversity ($H' = -\sum p_i \ln p_i$), Shannon Evenness ($J'$), detection counts, and relative proportions (explicitly reported as *vocal activity*, not population abundance).

3. **Layer 3 — Custom Soundscape ML Pipeline & Reporting**
   - `scripts/prepare_esc50.py`: Downloads ESC-50 and maps labels into `biological`, `natural_environmental`, and `human_generated` with a `group` (`fold`) column to prevent data leakage.
   - `src/model_training.py`: Independent Scikit-learn pipeline (Random Forest, SVM, Logistic Regression) with data validation, class-imbalance checks, group-based train/test split & CV, `joblib` persistence, and full evaluation metrics.
   - `src/prediction.py`: Loads saved models and predicts on new audio.
   - `src/environment_comparison.py`: Side-by-side Plotly comparisons across 2+ recordings.
   - `src/report_generator.py`: Exports CSV and PDF (`fpdf2`) reports including scientific limitations.

Setup (Windows PowerShell)

> Python:3.11 (64-bit) for tensorflow2.13.0 to 2.17.0` and birdnetlib compatibility.  
>Optional external tool: `ffmpeg` on `PATH` for MP3/M4A decoding (WAV/FLAC/OGG work directly via `soundfile`).

powershell
 1. Create and activate virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

3. Run unit tests
pytest

4. Launch the 9-page Streamlit dashboard
streamlit run app.py




powershell
python scripts/prepare_esc50.py --extract-features


Then upload `data/processed/esc50_features.csv` inside 6. Model Training in the dashboard.

Scientific Limitations

- Acoustic detections measure vocal activity, not true population abundance.
- Silence is never treated as ecological disturbance.
- ADI, AEI, and BI can be influenced by rain, wind, insects, or broadband anthropogenic noise.
- BirdNET results depend on pretrained model coverage and confidence thresholds.
- Custom ML performance depends on training dataset representativeness and leakage-free evaluation.

License

MIT License — see [LICENSE](LICENSE).
