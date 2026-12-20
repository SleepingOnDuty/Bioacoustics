# CBSE Class 11 Artificial Intelligence (Code 843) Project Report

## Project Title: Bioacoustics Environmental Analysis System
**SDG Alignment:** UN Sustainable Development Goal 15 — *Life on Land*

---

## 1. Problem Scoping (4Ws Canvas)

- **Who:** Students, citizen scientists, school eco-clubs, and conservation researchers monitoring local biodiversity and noise pollution.
- **What:** A software tool to inspect environmental audio recordings, estimate vocal bird activity, compute ecoacoustic indices (ADI, AEI, BI), profile ambient noise, and classify soundscapes into *biological*, *natural environmental*, or *human-generated* categories.
- **Where:** School campuses, urban parks, wetlands, residential neighborhoods, and forests.
- **Why:** Manual listening to hours of field audio is slow and subjective. Automated bioacoustics supports non-invasive biodiversity monitoring aligned with SDG 15.

## 2. Data Acquisition

- **User Recordings:** Uploaded WAV/MP3/FLAC/OGG files or live microphone input (`st.audio_input`).
- **Pretrained Inference (Layer 2):** BirdNET via `birdnetlib` (no custom training required; strictly separated from custom ML).
- **Custom ML Dataset (Layer 3):** ESC-50 environmental sound dataset downloaded and mapped by `scripts/prepare_esc50.py` into three soundscape classes:
  - `biological` (birds, insects, frogs, animals)
  - `natural_environmental` (rain, wind, waves, water, thunder, fire)
  - `human_generated` (traffic, engines, sirens, speech, machinery)

## 3. Data Exploration & Feature Engineering

- **Time-Domain:** Waveform plot, Overall RMS, Background RMS (10th percentile), Dynamic Range (dB), Zero-Crossing Rate (ZCR).
- **Frequency-Domain:** Mel Spectrogram (dB), Spectral Centroid, Spectral Bandwidth, Spectral Rolloff, 50–1500 Hz vs 2000–8000 Hz energy ratios.
- **Cepstral Features:** 13 MFCCs (mean and standard deviation).
- **Ecoacoustic Indices:** Acoustic Diversity Index (ADI), Acoustic Evenness Index (AEI), and Bioacoustic Index (BI).
- **Biodiversity Metrics:** Species Richness ($S$), Shannon Diversity ($H' = -\sum p_i \ln p_i$), Shannon Evenness ($J' = H' / \ln S$).

## 4. Modelling

Three independent Scikit-learn pipelines are implemented in `src/model_training.py`:
1. **Random Forest Classifier** (200 trees, `class_weight="balanced"`)
2. **Support Vector Machine (RBF kernel)** with `StandardScaler`
3. **Logistic Regression** with `StandardScaler`

**Leakage Prevention:** Group-based splitting (`GroupShuffleSplit`) and `GroupKFold` cross-validation keep clips from the same source fold separated between training and testing sets.

## 5. Evaluation

Models are evaluated using:
- Accuracy, Weighted Precision, Weighted Recall, Weighted F1-score
- Confusion Matrix (visualized with Plotly)
- Full Classification Report
- Cross-validation mean and standard deviation on the training split

## 6. Deployment

A 9-page interactive **Streamlit** dashboard (`app.py`) provides:
1. Home
2. Audio Analysis
3. Bird Identification
4. Biodiversity Analysis
5. Noise Analysis
6. Model Training
7. Model Evaluation & Prediction
8. Environment Comparison
9. Environmental Report (CSV & PDF export)

## 7. Scientific Limitations & Ethics

1. **Vocal activity ≠ population abundance:** One loud bird calling repeatedly produces many detections without implying a large population.
2. **Silence ≠ disturbance:** Silent recordings are explicitly flagged and never classified as ecological harm.
3. **Masking & broadband noise:** Wind, rain, and traffic can distort ADI, AEI, BI, and BirdNET confidence.
4. **Model bias:** Pretrained BirdNET coverage varies by region and species. Custom ML models depend on dataset balance and recording hardware.
5. **Privacy:** Avoid recording private human conversations in public or school settings without consent.
