# Main Streamlit app with all 9 pages for the Bioacoustics project.

import os
from datetime import date as dt_date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.acoustic_indices import compute_all_indices
from src.audio_processing import (
    load_audio,
    plot_mel_spectrogram,
    plot_waveform,
    save_audio_to_temp_wav,
)
from src.biodiversity_analysis import VOCAL_ACTIVITY_DISCLAIMER, compute_biodiversity_metrics
from src.bird_detection import (
    detect_birds,
    export_detections_csv,
    export_detections_json,
    is_birdnet_available,
)
from src.environment_comparison import (
    build_comparison_table,
    plot_biodiversity_comparison,
    plot_energy_ratio_comparison,
    plot_indices_comparison,
)
from src.feature_extraction import extract_features
from src.model_training import load_model_artifact, save_model_artifact, train_and_evaluate
from src.noise_analysis import analyze_noise
from src.prediction import predict_from_features
from src.report_generator import SCIENTIFIC_LIMITATIONS, generate_pdf_report, generate_summary_csv

MODELS_DIR = Path("models")
PAGES = [
    "1. Home",
    "2. Audio Analysis",
    "3. Bird Identification",
    "4. Biodiversity Analysis",
    "5. Noise Analysis",
    "6. Model Training",
    "7. Model Evaluation",
    "8. Environment Comparison",
    "9. Environmental Report",
]


def init_state():
    defaults = {
        "audio_data": None,
        "audio_features": None,
        "audio_indices": None,
        "noise_result": None,
        "detections_df": pd.DataFrame(),
        "biodiversity": None,
        "last_ml_result": None,
        "last_prediction": None,
        "comparison_records": [],
        "recording_meta": {
            "location": "",
            "date": str(dt_date.today()),
            "time": "",
            "environment_type": "Unknown",
        },
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_active_audio():
    audio = st.session_state.get("audio_data")
    if audio is None:
        st.info("Load or record an audio clip in **2. Audio Analysis** first.")
    return audio


def page_home():
    st.title("Bioacoustics Environmental Analysis")
    st.caption("CBSE Class 11 AI (Code 843) | SDG 15: Life on Land")

    st.write(
        "This dashboard analyzes environmental audio recordings using three separate layers:"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Layer 1: Signal & Indices")
        st.write("Waveform, Mel spectrogram, MFCCs, ADI, AEI, Bioacoustic Index, and noise analysis.")
    with c2:
        st.subheader("Layer 2: BirdNET")
        st.write("Pretrained bird species detection using `birdnetlib`, plus species richness and Shannon diversity.")
    with c3:
        st.subheader("Layer 3: Custom ML")
        st.write("Scikit-learn models (Random Forest, SVM, Logistic Regression) with group-based train/test split.")

    st.divider()
    bn_ok, bn_msg = is_birdnet_available()
    audio = st.session_state["audio_data"]
    st.write(f"- **Active Audio:** {audio['source_name'] if audio else 'None'}")
    st.write(f"- **BirdNET:** {'Ready' if bn_ok else f'Unavailable ({bn_msg})'}")
    saved_models = sorted(MODELS_DIR.glob("*.joblib")) if MODELS_DIR.exists() else []
    st.write(f"- **Saved Models:** {len(saved_models)}")

    with st.expander("Scientific Limitations"):
        for item in SCIENTIFIC_LIMITATIONS:
            st.write(f"- {item}")


def page_audio_analysis():
    st.header("2. Audio Analysis")
    st.write("Upload a WAV/MP3 recording or record straight from your microphone.")

    col_in, col_opts = st.columns([2, 1])
    with col_in:
        uploaded = st.file_uploader("Upload audio (WAV, MP3, FLAC, OGG)", type=["wav", "mp3", "flac", "ogg"])
        recorded = st.audio_input("Or record audio") if hasattr(st, "audio_input") else None

    with col_opts:
        target_sr = st.selectbox("Sample rate (Hz)", [16000, 22050, 32000, 44100, 48000], index=1)
        normalize = st.checkbox(
            "Normalize peak amplitude (default Off)",
            value=False,
            help="Keep unchecked so RMS energy stays comparable across clips.",
        )

    st.subheader("Recording Info")
    m1, m2, m3, m4 = st.columns(4)
    loc = m1.text_input("Location", value=st.session_state["recording_meta"].get("location", ""))
    rec_date = m2.text_input("Date", value=st.session_state["recording_meta"].get("date", str(dt_date.today())))
    rec_time = m3.text_input("Time (e.g., 06:30)", value=st.session_state["recording_meta"].get("time", ""))
    env_type = m4.selectbox(
        "Environment Type",
        ["Unknown", "Forest", "Urban Park", "Roadside / Traffic", "Wetland", "Residential", "Classroom / Indoor"],
    )

    source = uploaded if uploaded is not None else recorded
    if source is not None and st.button("Analyze Audio", type="primary"):
        try:
            name = getattr(source, "name", "mic_recording.wav")
            audio = load_audio(source, target_sr=int(target_sr), mono=True, normalize=normalize, source_name=name)
            feats = extract_features(audio["signal"], audio["sample_rate"])
            indices = compute_all_indices(audio["signal"], audio["sample_rate"])
            noise = analyze_noise(audio["signal"], audio["sample_rate"])

            st.session_state["audio_data"] = audio
            st.session_state["audio_features"] = feats
            st.session_state["audio_indices"] = indices
            st.session_state["noise_result"] = noise
            # reset old clip's detections/predictions so they don't mix into the new one
            st.session_state["detections_df"] = pd.DataFrame()
            st.session_state["biodiversity"] = None
            st.session_state["last_prediction"] = None
            st.session_state["recording_meta"] = {
                "location": loc,
                "date": rec_date,
                "time": rec_time,
                "environment_type": env_type,
            }
            st.success(f"Loaded **{audio['source_name']}** ({audio['duration_sec']:.2f}s @ {audio['sample_rate']} Hz).")
        except Exception as err:
            st.error(f"Could not analyze audio: {err}")

    audio = st.session_state.get("audio_data")
    if audio is not None:
        for w in audio["warnings"]:
            st.warning(w)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Duration (s)", f"{audio['duration_sec']:.2f}")
        c2.metric("Sample Rate (Hz)", audio["sample_rate"])
        c3.metric("Overall RMS", f"{audio['rms_overall']:.5f}")
        c4.metric("Silent?", "Yes" if audio["is_silent"] else "No")

        fig_w = plot_waveform(audio["signal"], audio["sample_rate"], title=f"Waveform - {audio['source_name']}")
        st.pyplot(fig_w)
        plt.close(fig_w)

        fig_m = plot_mel_spectrogram(audio["signal"], audio["sample_rate"], title=f"Mel Spectrogram - {audio['source_name']}")
        st.pyplot(fig_m)
        plt.close(fig_m)

        indices = st.session_state.get("audio_indices")
        if indices:
            st.subheader("Ecoacoustic Indices")
            ic1, ic2, ic3 = st.columns(3)
            ic1.metric("ADI (Diversity)", indices["ADI"])
            ic2.metric("AEI (Evenness)", indices["AEI"])
            ic3.metric("BI (Bioacoustic Index)", indices["BI"])

        feats = st.session_state.get("audio_features")
        if feats:
            with st.expander("View Extracted Features"):
                st.dataframe(pd.DataFrame([feats]).T.rename(columns={0: "value"}), use_container_width=True)

        if st.button("Add to Environment Comparison"):
            noise = st.session_state.get("noise_result") or {}
            bio = st.session_state.get("biodiversity") or {}
            meta = st.session_state.get("recording_meta") or {}
            rec = {
                "label": audio["source_name"],
                "location": meta.get("location", ""),
                "date": meta.get("date", ""),
                "time": meta.get("time", ""),
                "environment_type": meta.get("environment_type", "Unknown"),
                "duration_sec": round(audio["duration_sec"], 2),
                "rms_overall": round(audio["rms_overall"], 6),
                "is_silent": audio["is_silent"],
                "ADI": (indices or {}).get("ADI", 0.0),
                "AEI": (indices or {}).get("AEI", 0.0),
                "BI": (indices or {}).get("BI", 0.0),
                "background_rms_p10": round(float(noise.get("background_rms_p10", 0.0)), 6),
                "dynamic_range_db": noise.get("dynamic_range_db", 0.0),
                "low_freq_ratio_50_1500": noise.get("low_freq_ratio_50_1500", 0.0),
                "bio_freq_ratio_2000_8000": noise.get("bio_freq_ratio_2000_8000", 0.0),
                "species_richness": bio.get("species_richness", 0),
                "total_detections": bio.get("total_detections", 0),
                "shannon_diversity_H": bio.get("shannon_diversity_H", 0.0),
                "shannon_evenness_J": bio.get("shannon_evenness_J", 0.0),
            }
            st.session_state["comparison_records"].append(rec)
            st.success(f"Added **{audio['source_name']}** ({len(st.session_state['comparison_records'])} total).")


def page_bird_identification():
    st.header("3. Bird Identification (BirdNET)")
    audio = get_active_audio()
    if audio is None:
        return

    bn_ok, bn_msg = is_birdnet_available()
    if not bn_ok:
        st.warning(f"BirdNET isn't available: {bn_msg}")
        st.info("Install `birdnetlib` and `tensorflow` CPU in a Python 3.10 or 3.11 `.venv`.")

    c1, c2, c3 = st.columns(3)
    min_conf = c1.slider("Minimum confidence", 0.05, 0.95, 0.25, 0.05)
    lat = c2.text_input("Latitude (optional)", value="")
    lon = c3.text_input("Longitude (optional)", value="")

    if st.button("Run BirdNET", type="primary", disabled=not bn_ok):
        tmp_wav = None
        try:
            tmp_wav = save_audio_to_temp_wav(audio)
            lat_val = float(lat) if lat.strip() else None
            lon_val = float(lon) if lon.strip() else None
            df = detect_birds(tmp_wav, min_conf=min_conf, lat=lat_val, lon=lon_val)
            st.session_state["detections_df"] = df
            st.session_state["biodiversity"] = compute_biodiversity_metrics(df)
            if df.empty:
                st.info("No bird calls passed that confidence threshold.")
            else:
                st.success(f"Found {len(df)} detection(s).")
        except Exception as err:
            st.error(f"BirdNET error: {err}")
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    df = st.session_state.get("detections_df", pd.DataFrame())
    if not df.empty:
        st.dataframe(df, use_container_width=True)
        d1, d2 = st.columns(2)
        d1.download_button("Download CSV", export_detections_csv(df), "bird_detections.csv", "text/csv")
        d2.download_button("Download JSON", export_detections_json(df), "bird_detections.json", "application/json")


def page_biodiversity():
    st.header("4. Biodiversity Analysis")
    st.info(VOCAL_ACTIVITY_DISCLAIMER)

    df = st.session_state.get("detections_df", pd.DataFrame())
    if df.empty:
        st.write("Run **3. Bird Identification** or upload a detections CSV (needs a `common_name` column).")
        uploaded = st.file_uploader("Upload detections CSV", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            st.session_state["detections_df"] = df
        else:
            return

    bio = compute_biodiversity_metrics(df)
    st.session_state["biodiversity"] = bio

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Species Richness (S)", bio["species_richness"])
    c2.metric("Total Detections (N)", bio["total_detections"])
    c3.metric("Shannon Diversity (H')", bio["shannon_diversity_H"])
    c4.metric("Shannon Evenness (J')", bio["shannon_evenness_J"])

    table = bio["species_table"]
    if not table.empty:
        st.dataframe(table, use_container_width=True)
        fig = px.bar(table, x="species", y="detection_count", color="relative_proportion", title="Species Detection Counts")
        st.plotly_chart(fig, use_container_width=True)


def page_noise_analysis():
    st.header("5. Noise Analysis")
    audio = get_active_audio()
    if audio is None:
        return

    noise = st.session_state.get("noise_result")
    if noise is None:
        noise = analyze_noise(audio["signal"], audio["sample_rate"])
        st.session_state["noise_result"] = noise

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Background RMS (p10)", f"{noise['background_rms_p10']:.6f}")
    c2.metric("Dynamic Range (dB)", f"{noise['dynamic_range_db']:.2f}")
    c3.metric("50-1500 Hz Ratio", f"{noise['low_freq_ratio_50_1500']:.4f}")
    c4.metric("2000-8000 Hz Ratio", f"{noise['bio_freq_ratio_2000_8000']:.4f}")

    if noise["is_silent"]:
        st.warning(noise["interpretation"])
    else:
        st.info(noise["interpretation"])

    tdf = noise["temporal_activity"]
    if not tdf.empty:
        fig = px.line(tdf, x="start_sec", y="level_dbfs", markers=True, title="Activity Over Time (dBFS)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(tdf, use_container_width=True)


def page_model_training():
    st.header("6. Model Training")
    st.write("Upload a labeled feature CSV (for example from `scripts/prepare_esc50.py --extract-features`).")

    csv_file = st.file_uploader("Upload feature CSV", type=["csv"])
    if csv_file is None:
        return

    df = pd.read_csv(csv_file)
    st.write(f"Loaded **{df.shape[0]} rows** and **{df.shape[1]} columns**.")
    st.dataframe(df.head(5), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    target_idx = df.columns.tolist().index("label") if "label" in df.columns else 0
    target_col = c1.selectbox("Target column", df.columns.tolist(), index=target_idx)

    group_opts = ["None"] + df.columns.tolist()
    group_idx = group_opts.index("group") if "group" in group_opts else 0
    group_choice = c2.selectbox("Group column (prevents leakage)", group_opts, index=group_idx)
    model_name = c3.selectbox("Classifier", ["Random Forest", "SVM (RBF)", "Logistic Regression"])

    c4, c5 = st.columns(2)
    test_size = c4.slider("Test split fraction", 0.15, 0.40, 0.25, 0.05)
    cv_folds = c5.slider("CV folds", 2, 10, 5, 1)

    if st.button("Train Model", type="primary"):
        try:
            group_col = None if group_choice == "None" else group_choice
            res = train_and_evaluate(df, model_name, target_col, group_col, test_size, cv_folds)
            st.session_state["last_ml_result"] = res
            fname = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".joblib"
            saved_path = save_model_artifact(res, MODELS_DIR / fname)
            st.success(f"Saved trained model to `{saved_path}`.")
            for w in res["data_report"]["warnings"]:
                st.warning(w)
            st.json(res["metrics"])
        except Exception as err:
            st.error(f"Training failed: {err}")


def page_model_evaluation():
    st.header("7. Model Evaluation & Prediction")

    res = st.session_state.get("last_ml_result")
    saved_models = sorted(MODELS_DIR.glob("*.joblib")) if MODELS_DIR.exists() else []

    if res is None and saved_models:
        chosen = st.selectbox("Pick a saved model", [str(p) for p in saved_models])
        if st.button("Load Model"):
            res = load_model_artifact(chosen)
            st.session_state["last_ml_result"] = res

    if res is None:
        st.info("Train a model in **6. Model Training** first.")
        return

    st.subheader(f"Model: {res['model_name']}")
    m = res["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", m["accuracy"])
    c2.metric("Precision", m["precision_weighted"])
    c3.metric("Recall", m["recall_weighted"])
    c4.metric("F1 Score", m["f1_weighted"])

    st.write(f"- **Split:** {res.get('split_strategy', 'N/A')}")
    st.write(f"- **CV:** {res.get('cv_strategy', 'N/A')} (mean={res.get('cv_mean')}, std={res.get('cv_std')})")

    cm = np.asarray(res["confusion_matrix"])
    fig = px.imshow(
        cm,
        text_auto=True,
        x=res["classes"],
        y=res["classes"],
        labels={"x": "Predicted", "y": "Actual"},
        title="Confusion Matrix",
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Classification Report"):
        st.code(res.get("classification_report_text", ""))

    st.divider()
    st.subheader("Predict on Current Audio")
    feats = st.session_state.get("audio_features")
    if feats is None:
        st.info("Load an audio clip in **2. Audio Analysis** to test predictions.")
    elif st.button("Predict Soundscape Category"):
        pred = predict_from_features(res, feats)
        st.session_state["last_prediction"] = pred
        st.success(f"Predicted: **{pred['predicted_label']}**")
        if pred["probabilities"]:
            st.bar_chart(pd.Series(pred["probabilities"], name="Probability"))


def page_environment_comparison():
    st.header("8. Environment Comparison")
    records = st.session_state.get("comparison_records", [])
    if not records:
        st.info("Add recordings from **2. Audio Analysis** to compare them here.")
        return

    df = build_comparison_table(records)
    st.dataframe(df, use_container_width=True)

    if len(df) >= 2:
        st.plotly_chart(plot_indices_comparison(df), use_container_width=True)
        st.plotly_chart(plot_energy_ratio_comparison(df), use_container_width=True)
        st.plotly_chart(plot_biodiversity_comparison(df), use_container_width=True)
    else:
        st.warning("Add at least 2 recordings to see the comparison charts.")

    if st.button("Clear List"):
        st.session_state["comparison_records"] = []
        st.rerun()


def page_report():
    st.header("9. Environmental Report")
    audio = get_active_audio()
    if audio is None:
        return

    meta = st.session_state.get("recording_meta") or {}
    rec_info = {
        "File": audio["source_name"],
        "Duration (s)": round(audio["duration_sec"], 2),
        "Sample Rate (Hz)": audio["sample_rate"],
        "Normalized": audio["normalized"],
        "Location": meta.get("location", ""),
        "Date": meta.get("date", ""),
        "Time": meta.get("time", ""),
        "Environment Type": meta.get("environment_type", "Unknown"),
    }

    indices = st.session_state.get("audio_indices")
    bio = st.session_state.get("biodiversity")
    noise = st.session_state.get("noise_result")
    det_df = st.session_state.get("detections_df", pd.DataFrame())
    ml_pred = st.session_state.get("last_prediction")
    comp_records = st.session_state.get("comparison_records", [])
    comp_df = build_comparison_table(comp_records) if comp_records else None

    csv_str = generate_summary_csv(rec_info, indices, bio, noise, ml_pred)
    pdf_bytes = generate_pdf_report(rec_info, det_df, indices, bio, noise, ml_pred, comp_df)

    stem = Path(audio["source_name"]).stem
    c1, c2 = st.columns(2)
    c1.download_button("Download Summary CSV", csv_str, f"{stem}_report.csv", "text/csv")
    c2.download_button("Download PDF Report", pdf_bytes, f"{stem}_report.pdf", "application/pdf")

    with st.expander("Scientific Limitations Included in PDF"):
        for item in SCIENTIFIC_LIMITATIONS:
            st.write(f"- {item}")


def main():
    st.set_page_config(page_title="Bioacoustics Dashboard", layout="wide")
    init_state()

    st.sidebar.title("Bioacoustics")
    st.sidebar.caption("CBSE Class 11 AI (Code 843)")
    page = st.sidebar.radio("Go to", PAGES)

    pages_map = {
        PAGES[0]: page_home,
        PAGES[1]: page_audio_analysis,
        PAGES[2]: page_bird_identification,
        PAGES[3]: page_biodiversity,
        PAGES[4]: page_noise_analysis,
        PAGES[5]: page_model_training,
        PAGES[6]: page_model_evaluation,
        PAGES[7]: page_environment_comparison,
        PAGES[8]: page_report,
    }
    pages_map[page]()


if __name__ == "__main__":
    main()
